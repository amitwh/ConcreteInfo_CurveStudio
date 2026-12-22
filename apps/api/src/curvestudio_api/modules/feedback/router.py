"""The HTTP surface of feedback: one endpoint the web and desktop apps post to, anonymous
or signed in. No query is written here; the rules live in the service."""

import hashlib

from fastapi import APIRouter, BackgroundTasks, Request

from curvestudio_api.deps import Ctx, Db, OptionalUser, client_ip
from curvestudio_api.errors import STATUS_CODES, ApiError
from curvestudio_api.modules.feedback import service
from curvestudio_api.modules.feedback.schemas import FeedbackIn, FeedbackReceivedOut

router = APIRouter(prefix="/feedback", tags=["feedback"])

_FEEDBACK_ERROR_STATUS: dict[str, int] = {"RATE_LIMITED": 429}


def _feedback_error(exc: service.FeedbackError) -> ApiError:
    """A feedback refusal as the envelope: its code in ``detail``, the HTTP status beside it."""
    status = _FEEDBACK_ERROR_STATUS[exc.code]
    return ApiError(status, STATUS_CODES[status], exc.message, {"code": exc.code})


def _ip_hash(address: str) -> str:
    """The client address as a SHA-256 digest — the throttle's key and the only trace of it
    the table keeps; the raw address is never stored."""
    return hashlib.sha256(address.encode("utf-8")).hexdigest()


@router.post("", response_model=FeedbackReceivedOut)
def receive_feedback(
    body: FeedbackIn,
    request: Request,
    background: BackgroundTasks,
    ctx: Ctx,
    db: Db,
    user: OptionalUser,
) -> FeedbackReceivedOut:
    """Store one message about the app and e-mail a copy to the owner, with the submitter's
    address on the Reply-To so the answer is one Reply away. Anonymous posts are welcome; a
    bearer token, when present, attaches the account.

    422 when the body does not validate, 429 ``RATE_LIMITED`` past five messages in an hour
    from one account (or, anonymous, one address). The answer is always ``{"received":
    true}`` once the row is stored — even when the owner's copy could not be sent."""
    try:
        row = service.receive(
            db, ctx.settings, body, user=user, ip_hash=_ip_hash(client_ip(request))
        )
    except service.FeedbackError as exc:
        raise _feedback_error(exc) from exc
    background.add_task(service.notify, ctx.session_factory, row.id)
    return FeedbackReceivedOut(received=True)
