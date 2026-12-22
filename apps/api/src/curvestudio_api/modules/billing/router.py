"""The HTTP surface of the billing domain: the account's own subscription, and the one
anonymous endpoint Razorpay's webhooks post to."""

from typing import Any

from fastapi import APIRouter, Request

from curvestudio_api.deps import Ctx, CurrentUser, Db
from curvestudio_api.errors import STATUS_CODES, ApiError, not_found
from curvestudio_api.logging_setup import get_logger, log_fields
from curvestudio_api.modules.billing import service
from curvestudio_api.modules.billing.schemas import (
    BillingStatusOut,
    SubscribeOut,
    SubscriptionOut,
)

router = APIRouter(prefix="/billing", tags=["billing"])
_log = get_logger("billing-routes")

_BILLING_ERROR_STATUS: dict[str, int] = {
    "BILLING_OFF": 503,
    "BILLING_NOT_ENABLED": 403,
    "BILLING_INVALID": 409,
    "RAZORPAY_ERROR": 502,
    "RAZORPAY_UNREACHABLE": 502,
}


def _billing_error(exc: service.BillingError) -> ApiError:
    """A billing refusal as the envelope: its code in ``detail``, the HTTP status beside it."""
    status = _BILLING_ERROR_STATUS[exc.code]
    return ApiError(status, STATUS_CODES[status], exc.message, {"code": exc.code})


def _subscription_out(row: Any) -> SubscriptionOut:
    """A stored subscription row as the answer's body."""
    return SubscriptionOut(
        id=row.id,
        status=row.status,
        plan=row.plan,
        current_period_end=row.current_period_end,
        cancel_at_cycle_end=row.cancel_at_cycle_end,
        created_at=row.created_at,
    )


@router.get("/status", response_model=BillingStatusOut, tags=["billing"])
def billing_status(user: CurrentUser, ctx: Ctx, db: Db) -> BillingStatusOut:
    """The connector's state, the plan it sells and the account's subscription, if any.
    Answers 200 whether the connector is configured or not."""
    return BillingStatusOut(**service.status(db, ctx.settings, user))


@router.post("/subscribe", response_model=SubscribeOut, tags=["billing"])
def subscribe(user: CurrentUser, ctx: Ctx, db: Db) -> SubscribeOut:
    """Start a subscription: Razorpay creates it and the answer carries the link to its
    hosted subscription page, which the web app opens in a new tab. The plan moves to
    ``hosted`` only when Razorpay's webhook confirms the first charge.

    503 ``BILLING_OFF`` while the connector is unconfigured, 403 ``BILLING_NOT_ENABLED``
    before the opening date, 409 ``BILLING_INVALID`` for an account already subscribed, 502
    when Razorpay refuses or cannot be reached."""
    try:
        row, checkout_url = service.subscribe(db, ctx.settings, user)
    except service.BillingError as exc:
        raise _billing_error(exc) from exc
    return SubscribeOut(subscription=_subscription_out(row), checkout_url=checkout_url)


@router.get("/subscription", response_model=SubscriptionOut, tags=["billing"])
def get_subscription(user: CurrentUser, db: Db) -> SubscriptionOut:
    """The account's subscription. 404 while the account holds none."""
    row = service.latest(db, user)
    if row is None:
        raise not_found("subscription")
    return _subscription_out(row)


@router.post("/subscription/cancel", response_model=SubscriptionOut, tags=["billing"])
def cancel_subscription(user: CurrentUser, ctx: Ctx, db: Db) -> SubscriptionOut:
    """Cancel the account's subscription at the end of the paid cycle; the plan override
    stays until Razorpay's ``subscription.cancelled`` webhook confirms the cycle ended.

    409 ``BILLING_INVALID`` when the account holds no cancellable subscription."""
    try:
        row = service.cancel(db, ctx.settings, user)
    except service.BillingError as exc:
        raise _billing_error(exc) from exc
    return _subscription_out(row)


@router.post("/webhook", tags=["billing"])
async def webhook(request: Request, ctx: Ctx, db: Db) -> dict[str, bool]:
    """Apply one webhook delivery Razorpay posts when a subscription changes.

    Anonymous: the signature over the raw body, HMAC-SHA256 with the webhook secret, is the
    authentication — a body whose signature does not verify is answered 400. A verified event
    is always answered 200 (Razorpay retries anything else for a day), even when it names an
    unknown subscription or cannot be applied: the event is stored, and the ``event_id``
    unique constraint makes a redelivery a no-op.

    The body is read off the ``Request`` and not through a ``Body`` parameter because a
    ``bytes`` parameter makes FastAPI parse an ``application/json`` body first — Razorpay's
    own content type — and refuse the delivery as unparseable before the signature ever ran.
    """
    signature = request.headers.get("X-Razorpay-Signature", "")
    event_id = request.headers.get("X-Razorpay-Event-Id", "")
    body = await request.body()
    try:
        service.handle_webhook(db, ctx.settings, body, signature, event_id)
    except service.BadWebhookSignature as exc:
        # A 400, not the subscription flows' 409: an unverifiable body is a bad request, and
        # the only refusal Razorpay's retries can benefit from.
        raise ApiError(400, STATUS_CODES[400], exc.message, {"code": exc.code}) from exc
    except service.BillingError as exc:
        # A verified delivery we could not use (a body Razorpay signed but we cannot parse):
        # answered 200, for a retry would bring the same body back.
        _log.warning(
            "a webhook delivery could not be used",
            extra=log_fields(code=exc.code, event_id=event_id[:100]),
        )
    except Exception:
        _log.exception("a webhook delivery failed")
    return {"received": True}
