"""The Razorpay subscription connector: subscribe, cancel, webhooks and the lapse pass.

A subscriber buys the ``hosted`` plan (₹99 a month) through Razorpay's hosted subscription
page: creating the subscription returns a ``short_url``, the web app opens it in a new tab,
and from then on Razorpay drives the money and tells this server what happened by webhook.
An active subscription moves the account to the ``hosted`` plan through
``quotas.set_plan_override`` — the shipped plan resolver stays the only source of limits —
and an ended one returns it to the resolver's fallback (``free`` while billing is on).

The whole connector stays closed until ``CURVESTUDIO_BILLING_ENABLED_AT`` (27 January 2027
IST by default), so nothing can be sold before the launch date even on a fully configured
install. Nothing here blocks sign-in, and nothing deletes data: every public function
refuses with ``BILLING_OFF`` while the connector is unconfigured, and a lapsed subscription
only clears the plan override. The key secret and the webhook secret are never written to an
audit row or a log line — lines name at most the subscription id, the event id and the event
type (amounts may appear; secrets never).

Razorpay contract (verified against razorpay.com/docs, December 2026): create is
``POST /v1/subscriptions`` (``plan_id``, ``total_count`` — at most 1,200 monthly cycles, i.e.
Razorpay's 100-year ceiling — ``customer_notify=1``, ``notes``), answered with ``id``,
``status`` and the ``short_url`` of the authorisation page; cancel is
``POST /v1/subscriptions/:id/cancel`` with ``cancel_at_cycle_end``; webhooks sign the raw
body with HMAC-SHA256 (keyed with the webhook secret) in ``X-Razorpay-Signature``, carry a
unique per-event id in ``X-Razorpay-Event-Id``, and nest the entities at
``payload.subscription.entity`` and ``payload.payment.entity``. Razorpay has no
``subscription.expired`` event today; the dispatch below accepts one anyway, in case a
future payload names it.
"""

import base64
import hmac
import json
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from curvestudio_api import audit
from curvestudio_api.logging_setup import get_logger, log_fields
from curvestudio_api.modules.billing.models import BillingEvent, Subscription
from curvestudio_api.orm import User
from curvestudio_api.quotas import set_plan_override
from curvestudio_api.settings import Settings
from curvestudio_api.timeutil import IST, utcnow
from curvestudio_api.timeutil import to_ist_iso as _ist

HTTP_TIMEOUT_S = 5.0

ENABLED_FROM_DEFAULT = datetime(2027, 1, 27, 0, 0, 0, tzinfo=IST)
"""The launch date: subscriptions open here when ``CURVESTUDIO_BILLING_ENABLED_AT`` is unset."""
PRICE_PAISE = 9900
CURRENCY = "INR"
HOSTED_PLAN = "hosted"
MAX_TOTAL_CYCLES = 1200
"""Razorpay allows subscriptions of at most 100 years; 1,200 monthly cycles is that ceiling."""
LAPSE_GRACE = timedelta(days=3)
"""How long an overdue cycle is left alone: Razorpay retries a failed charge before giving up."""

SUBSCRIBE_PATH = "/subscriptions"

CREATED = "created"
AUTHENTICATED = "authenticated"
ACTIVE = "active"
PENDING = "pending"
HALTED = "halted"
CANCELLED = "cancelled"
COMPLETED = "completed"
EXPIRED = "expired"
"""Razorpay's subscription statuses, mirrored verbatim into ``subscriptions.status``."""
LIVE = frozenset({CREATED, AUTHENTICATED, ACTIVE, PENDING, HALTED})
"""The statuses a subscription can still be cancelled in; the rest are over."""
BLOCKING = frozenset({ACTIVE, PENDING})
"""The statuses that keep an account from starting a second subscription."""

ACTIVATING_EVENTS = frozenset({"subscription.activated", "subscription.charged"})
ENDING_EVENTS = frozenset(
    {
        "subscription.cancelled",
        "subscription.completed",
        "subscription.expired",
        "subscription.halted",
    }
)
STATUS_EVENTS = frozenset({"subscription.pending"}) | ACTIVATING_EVENTS | ENDING_EVENTS
"""The events whose payload's subscription status is written onto the row."""

_log = get_logger("billing")


class BillingError(Exception):
    """A refusal the routes turn into an error envelope; ``code`` is the machine-readable one."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class RazorpayUnreachable(BillingError):
    """Razorpay could not be reached, or answered something that is not its API."""

    def __init__(self, message: str = "the payment service could not be reached") -> None:
        super().__init__("RAZORPAY_UNREACHABLE", message)


class BadWebhookSignature(BillingError):
    """A webhook whose signature does not verify (its code is still ``BILLING_INVALID``)."""

    def __init__(self, message: str = "the webhook signature does not verify") -> None:
        super().__init__("BILLING_INVALID", message)


def razorpay_configured(settings: Settings) -> bool:
    """Whether this installation has the Razorpay connector configured.

    Every secret and id must be present: a half-configured connector is an off one, so a
    missing webhook secret can never leave signed webhooks unverified.
    """
    return bool(
        settings.razorpay_key_id.strip()
        and settings.razorpay_key_secret is not None
        and settings.razorpay_key_secret.get_secret_value().strip()
        and settings.razorpay_webhook_secret is not None
        and settings.razorpay_webhook_secret.get_secret_value().strip()
        and settings.razorpay_plan_id.strip()
    )


def enabled_from(settings: Settings) -> datetime:
    """The first instant (IST) subscriptions may be sold: the setting, else the launch date."""
    return settings.billing_enabled_at or ENABLED_FROM_DEFAULT


def open_at(settings: Settings, now: datetime | None = None) -> bool:
    """Whether the connector is configured and past its opening date."""
    return razorpay_configured(settings) and (now or utcnow()) >= enabled_from(settings)


def _require_configured(settings: Settings) -> None:
    if not razorpay_configured(settings):
        raise BillingError(
            "BILLING_OFF", "the payment connector is not configured on this installation"
        )


def _require_open(settings: Settings) -> None:
    if not open_at(settings):
        raise BillingError(
            "BILLING_NOT_ENABLED",
            f"subscriptions open on {_ist(enabled_from(settings))}",
        )


def _razorpay_json(
    settings: Settings, path: str, payload: dict[str, Any] | None = None
) -> dict[str, Any]:
    """POST ``payload`` as JSON (GET when it is ``None``) to Razorpay and parse its answer.

    Authenticated with the API keys over HTTP Basic. Tests monkeypatch this function; nothing
    else talks to the network.

    Raises:
        BillingError: ``RAZORPAY_ERROR`` on a non-2xx response (the API refused the request).
        RazorpayUnreachable: on a timeout, a network failure, or a body that is not a JSON
            object.
    """
    assert settings.razorpay_key_secret is not None
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        settings.razorpay_url.rstrip("/") + path, data=body, method="POST" if body else "GET"
    )
    if body is not None:
        request.add_header("Content-Type", "application/json")
    request.add_header("Accept", "application/json")
    basic = base64.b64encode(
        f"{settings.razorpay_key_id}:{settings.razorpay_key_secret.get_secret_value()}".encode()
    ).decode("ascii")
    request.add_header("Authorization", f"Basic {basic}")
    try:
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_S) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            answer = json.loads(exc.read())
            if isinstance(answer, dict):
                error = answer.get("error")
                if isinstance(error, dict) and isinstance(error.get("description"), str):
                    detail = f": {error['description'][:200]}"
        except OSError, ValueError:  # its body was no Razorpay error answer either (PEP 758)
            detail = ""
        raise BillingError(
            "RAZORPAY_ERROR", f"the payment service returned HTTP {exc.code}{detail}"
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RazorpayUnreachable("could not reach the payment service") from exc
    try:
        answer = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RazorpayUnreachable("the payment service returned invalid JSON") from exc
    if not isinstance(answer, dict):
        raise RazorpayUnreachable("the payment service returned an unexpected JSON value")
    return answer


def _row_for(db: Session, razorpay_subscription_id: str) -> Subscription | None:
    return db.scalar(
        select(Subscription).where(
            Subscription.razorpay_subscription_id == razorpay_subscription_id
        )
    )


def latest(db: Session, user: User) -> Subscription | None:
    """The account's newest subscription row, or ``None`` when it never subscribed."""
    return db.scalar(
        select(Subscription)
        .where(Subscription.user_id == user.id)
        .order_by(Subscription.created_at.desc())
        .limit(1)
    )


def _as_datetime(value: object) -> datetime | None:
    """Razorpay's Unix-timestamp field as an aware UTC datetime; ``None`` when absent."""
    if not isinstance(value, int) or isinstance(value, bool):
        return None
    return datetime.fromtimestamp(value, tz=UTC)


def status(db: Session, settings: Settings, user: User) -> dict[str, Any]:
    """What the billing page needs to draw itself: the connector's state, the price and the
    account's subscription, if any.

    Answers even while the connector is unconfigured (``configured`` false, ``enabled_at`` and
    ``subscription`` null); it never raises ``BILLING_OFF``.
    """
    configured = razorpay_configured(settings)
    row = latest(db, user)
    return {
        "configured": configured,
        "open": open_at(settings),
        "enabled_at": _ist(enabled_from(settings)) if configured else None,
        "price_paise": PRICE_PAISE,
        "currency": CURRENCY,
        "plan": HOSTED_PLAN,
        "subscription": None
        if row is None
        else {
            "id": row.id,
            "status": row.status,
            "plan": row.plan,
            "current_period_end": row.current_period_end,
            "cancel_at_cycle_end": row.cancel_at_cycle_end,
            "created_at": row.created_at,
        },
    }


def subscribe(db: Session, settings: Settings, user: User) -> tuple[Subscription, str]:
    """Start a subscription for ``user``: create it at Razorpay and store the row.

    The plan moves to ``hosted`` only when Razorpay's ``subscription.activated`` or
    ``subscription.charged`` webhook confirms the payment, never here: the row this returns
    sits at ``created`` until the customer finishes the hosted page's authorisation.

    Returns:
        The stored row and the ``short_url`` of Razorpay's hosted subscription page, which
        the web app opens in a new tab.

    Raises:
        BillingError: ``BILLING_OFF``, ``BILLING_NOT_ENABLED`` (before the opening date),
            ``BILLING_INVALID`` (the account already holds an active or pending
            subscription), ``RAZORPAY_ERROR``, ``RAZORPAY_UNREACHABLE``.
    """
    _require_configured(settings)
    _require_open(settings)
    held = latest(db, user)
    if held is not None and held.status in BLOCKING:
        raise BillingError("BILLING_INVALID", "this account already has a subscription")
    answer = _razorpay_json(
        settings,
        SUBSCRIBE_PATH,
        {
            "plan_id": settings.razorpay_plan_id,
            "total_count": max(1, min(settings.razorpay_total_cycles, MAX_TOTAL_CYCLES)),
            "customer_notify": 1,
            "notes": {"user_id": str(user.id), "email": user.email},
        },
    )
    subscription_id = answer.get("id")
    checkout_url = answer.get("short_url")
    if not isinstance(subscription_id, str) or not subscription_id:
        raise BillingError("RAZORPAY_ERROR", "the payment service returned no subscription id")
    if not isinstance(checkout_url, str) or not checkout_url:
        raise BillingError("RAZORPAY_ERROR", "the payment service returned no checkout link")
    status_value = answer.get("status")
    row = Subscription(
        user_id=user.id,
        razorpay_subscription_id=subscription_id,
        status=status_value if isinstance(status_value, str) and status_value else CREATED,
        plan=HOSTED_PLAN,
        current_period_end=_as_datetime(answer.get("current_end")),
    )
    db.add(row)
    audit.record(
        db,
        "user.subscription_created",
        "user",
        user_id=user.id,
        entity_id=user.id,
        detail={"subscription_id": subscription_id},
    )
    db.commit()
    return row, checkout_url


def cancel(db: Session, settings: Settings, user: User) -> Subscription:
    """Cancel ``user``'s subscription at the end of the paid cycle, so the service the
    account already paid for is not cut short. The override stays until Razorpay's
    ``subscription.cancelled`` webhook says the cycle really ended.

    Raises:
        BillingError: ``BILLING_OFF``, ``BILLING_INVALID`` when the account holds no
            cancellable subscription, ``RAZORPAY_ERROR``, ``RAZORPAY_UNREACHABLE``.
    """
    _require_configured(settings)
    row = latest(db, user)
    if row is None or row.status not in LIVE:
        raise BillingError("BILLING_INVALID", "this account has no subscription to cancel")
    answer = _razorpay_json(
        settings,
        f"{SUBSCRIBE_PATH}/{row.razorpay_subscription_id}/cancel",
        {"cancel_at_cycle_end": True},
    )
    answer_status = answer.get("status")
    if isinstance(answer_status, str) and answer_status:
        row.status = answer_status
    row.cancel_at_cycle_end = True
    audit.record(
        db,
        "user.subscription_cancelled",
        "user",
        user_id=user.id,
        entity_id=user.id,
        detail={"subscription_id": row.razorpay_subscription_id},
    )
    db.commit()
    return row


def _verify_signature(body: bytes, signature: str, settings: Settings) -> None:
    """Razorpay signs the raw request body with HMAC-SHA256, keyed with the webhook secret.

    Raises:
        BadWebhookSignature: when the header is missing or the digests differ.
    """
    assert settings.razorpay_webhook_secret is not None
    expected = hmac.new(
        settings.razorpay_webhook_secret.get_secret_value().encode("utf-8"), body, sha256
    ).hexdigest()
    if not signature or not hmac.compare_digest(expected, signature):
        raise BadWebhookSignature()


def _subscription_entity(answer: dict[str, Any]) -> dict[str, Any]:
    """The nested subscription entity of a webhook payload; an empty one when absent."""
    payload = answer.get("payload")
    subscription = payload.get("subscription") if isinstance(payload, dict) else None
    entity = subscription.get("entity") if isinstance(subscription, dict) else None
    return entity if isinstance(entity, dict) else {}


def _payment_entity(answer: dict[str, Any]) -> dict[str, Any]:
    """The nested payment entity of a webhook payload; an empty one when absent."""
    payload = answer.get("payload")
    payment = payload.get("payment") if isinstance(payload, dict) else None
    entity = payment.get("entity") if isinstance(payment, dict) else None
    return entity if isinstance(entity, dict) else {}


def _move_override(db: Session, user: User, plan: str | None) -> None:
    """Set (or clear) the account's plan override, unless it already stands: a monthly
    ``subscription.charged`` must not stack a ``{"from": "hosted", "to": "hosted"}`` audit
    row for a change that is not one."""
    if user.plan_override != plan:
        set_plan_override(db, user, plan, actor=None)


def _dispatch(
    db: Session, answer: dict[str, Any], event_type: str, event_id: str, row: Subscription
) -> None:
    """Move the row, and the account's plan with it, to what the event says.

    A charge also records the payment id and checks its amount against the plan price — a
    mismatch is logged, never raised: the webhook is Razorpay's word, and failing it would
    only bring the same delivery back.
    """
    entity = _subscription_entity(answer)
    new_status = entity.get("status")
    if isinstance(new_status, str) and new_status:
        row.status = new_status
    period_end = _as_datetime(entity.get("current_end"))
    if period_end is not None:
        row.current_period_end = period_end
    if event_type == "subscription.charged":
        payment = _payment_entity(answer)
        payment_id = payment.get("id")
        if isinstance(payment_id, str) and payment_id:
            row.last_payment_id = payment_id
        amount = payment.get("amount")
        if amount is not None and amount != PRICE_PAISE:
            _log.warning(
                "a subscription charge carried an unexpected amount",
                extra=log_fields(subscription_id=row.razorpay_subscription_id, amount=amount),
            )
    user = db.get(User, row.user_id)
    if user is None:  # the account went away; the cascade takes the row with it
        return
    if event_type in ACTIVATING_EVENTS:
        noted = entity.get("notes")
        noted_user_id = noted.get("user_id") if isinstance(noted, dict) else None
        if noted_user_id is not None and str(noted_user_id) != str(user.id):
            _log.warning(
                "a webhook named another account than the subscription's own",
                extra=log_fields(subscription_id=row.razorpay_subscription_id, event_id=event_id),
            )
        _move_override(db, user, HOSTED_PLAN)
        audit.record(
            db,
            "user.subscription_charged"
            if event_type == "subscription.charged"
            else "user.subscription_activated",
            "user",
            user_id=None,
            entity_id=user.id,
            detail={"subscription_id": row.razorpay_subscription_id, "plan": HOSTED_PLAN},
        )
    elif event_type in ENDING_EVENTS:
        _move_override(db, user, None)
        audit.record(
            db,
            "user.subscription_ended",
            "user",
            user_id=None,
            entity_id=user.id,
            detail={"subscription_id": row.razorpay_subscription_id, "status": row.status},
        )


def handle_webhook(
    db: Session, settings: Settings, body: bytes, signature: str, event_id: str
) -> str:
    """Verify, store and apply one webhook delivery; returns its event id.

    ``event_id`` is the value of Razorpay's ``X-Razorpay-Event-Id`` header, unique per event
    and kept across its automatic retries: the ``billing_events`` unique constraint is the
    idempotency guard, so a redelivery is a no-op that answers the same id. An event naming a
    subscription this server has never seen is recorded and otherwise ignored — webhooks never
    create rows. Everything past the signature check commits nothing but its own answer; a
    delivery the server cannot apply still returns, so Razorpay's retries stop there.

    Raises:
        BadWebhookSignature: when the signature does not verify (the router answers 400).
        BillingError: ``BILLING_INVALID`` for a body that is not a usable webhook payload, or
            a missing event id (the router answers 200 — a verified delivery is not retried
            into anything better), or ``BILLING_OFF`` while unconfigured.
    """
    _require_configured(settings)
    _verify_signature(body, signature, settings)
    try:
        answer = json.loads(body)
    except json.JSONDecodeError as exc:
        raise BillingError("BILLING_INVALID", "the webhook body is not valid JSON") from exc
    if not isinstance(answer, dict):
        raise BillingError("BILLING_INVALID", "the webhook body is not a JSON object")
    if not isinstance(event_id, str) or not event_id.strip():
        raise BillingError("BILLING_INVALID", "the webhook names no event id")
    event_type = answer.get("event")
    if not isinstance(event_type, str) or not event_type.strip():
        raise BillingError("BILLING_INVALID", "the webhook names no event type")
    event_id = event_id.strip()

    entity = _subscription_entity(answer)
    subscription_id = entity.get("id")
    row = (
        _row_for(db, subscription_id)
        if isinstance(subscription_id, str) and subscription_id
        else None
    )
    try:
        db.add(
            BillingEvent(
                event_id=event_id,
                event_type=event_type,
                subscription_row_id=row.id if row is not None else None,
                payload=answer,
            )
        )
        db.flush()
    except IntegrityError:
        # Razorpay delivered this event before (its retries keep the event id); the first
        # delivery already did the work, so this one stops here.
        db.rollback()
        return event_id
    if row is not None and event_type in STATUS_EVENTS:
        _dispatch(db, answer, event_type, event_id, row)
    db.commit()
    return event_id


def lapse_overdue(db: Session, settings: Settings, now: datetime | None = None) -> int:
    """End every active subscription whose paid cycle ran out more than a grace day-count ago
    and no webhook renewed it: Razorpay retries a failed charge for a while, so the account
    keeps its plan through the retries and falls back after them.

    Returns:
        How many subscriptions were lapsed.

    Raises:
        BillingError: ``BILLING_OFF``. Nothing is deleted; only the plan override is cleared.
    """
    _require_configured(settings)
    at = now or utcnow()
    rows = db.scalars(
        select(Subscription).where(
            Subscription.status == ACTIVE, Subscription.current_period_end < at - LAPSE_GRACE
        )
    ).all()
    lapsed = 0
    for row in rows:
        user = db.get(User, row.user_id)
        if user is None:  # the cascade takes the row with the account; nothing to audit
            continue
        lapsed += 1
        row.status = EXPIRED
        set_plan_override(db, user, None, actor=None)
        audit.record(
            db,
            "user.subscription_lapsed",
            "user",
            user_id=None,
            entity_id=user.id,
            detail={"subscription_id": row.razorpay_subscription_id},
        )
    if lapsed:
        db.commit()
    return lapsed
