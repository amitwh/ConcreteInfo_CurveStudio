"""The rules for feedback: the hourly throttle, the row, the audit line and the owner's mail.

Anonymous submissions are allowed — the user who cannot sign in is often exactly the one
with something to say — so the throttle keys on the SHA-256 digest of the client address,
or on the account when the request carries one, and counts the rows in the database rather
than anything in memory. The count is therefore honest across every API worker serving the
application, not just the one that took the request.

The owner's copy is e-mailed after the row has committed, as the router's background task
with its own database session: the request is never held open on SMTP, and a send that
fails is only logged — the row stays, and the endpoint still answers 200. Feedback is never
lost to an SMTP hiccup. The audit line names the category, the message's length and whether
there is a reply address, never the message or the address itself (the table holds those;
the append-only trail does not).
"""

import uuid
from datetime import timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from curvestudio_api import audit, mailer
from curvestudio_api.db import SessionFactory
from curvestudio_api.logging_setup import get_logger, log_fields
from curvestudio_api.modules.feedback.models import Feedback
from curvestudio_api.modules.feedback.schemas import FeedbackIn
from curvestudio_api.orm import User
from curvestudio_api.settings import Settings
from curvestudio_api.timeutil import to_ist_iso, utcnow

CONTACT_EMAIL = "amit@concreteinfo.in"
"""Where feedback goes: the address the site prints on every page (the web app's
``homepage.ts`` and the desktop app's dialogs repeat the same literal — no API setting
holds it, so this module is the API's one mention of it)."""

THROTTLE_LIMIT = 5
THROTTLE_WINDOW = timedelta(hours=1)

_log = get_logger("feedback")


class FeedbackError(Exception):
    """A refusal the routes turn into an error envelope; ``code`` is the machine-readable one."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _recent_count(db: Session, *, user: User | None, ip_hash: str | None) -> int:
    """The rows of the last hour from this account, or from this address when anonymous.

    With neither an account nor a client address there is nothing to key on, and the count
    is zero: some other layer (the proxy's limits) has to answer for that case.
    """
    if user is not None:
        matches = Feedback.user_id == user.id
    elif ip_hash is not None:
        matches = Feedback.ip_hash == ip_hash
    else:
        return 0
    return (
        db.scalar(
            select(func.count())
            .select_from(Feedback)
            .where(matches, Feedback.created_at >= utcnow() - THROTTLE_WINDOW)
        )
        or 0
    )


def receive(
    db: Session,
    settings: Settings,
    payload: FeedbackIn,
    *,
    user: User | None,
    ip_hash: str | None,
) -> Feedback:
    """Store one message and say so in the audit trail.

    At most ``THROTTLE_LIMIT`` messages arrive per account, or per address when anonymous,
    in any rolling hour; a further one is refused with ``RATE_LIMITED`` and nothing is
    written. The ``settings`` argument keeps the module's signature in the shape every
    service takes (the billing connector's does the same); nothing in the rules here is
    tunable yet.

    Returns:
        The stored row, committed.
    """
    if _recent_count(db, user=user, ip_hash=ip_hash) >= THROTTLE_LIMIT:
        raise FeedbackError("RATE_LIMITED", "too much feedback from here; try again later")
    row = Feedback(
        user_id=user.id if user is not None else None,
        email=payload.email,
        name=payload.name,
        category=payload.category,
        message=payload.message,
        page=payload.page,
        ip_hash=ip_hash,
    )
    db.add(row)
    db.flush()  # the row's id, so the audit line can name it
    audit.record(
        db,
        "feedback.received",
        "feedback",
        user_id=user.id if user is not None else None,
        entity_id=row.id,
        detail={
            "category": payload.category,
            "chars": len(payload.message),
            "has_email": payload.email is not None,
        },
    )
    db.commit()
    return row


def _who(row: Feedback) -> str:
    """The human-readable submitter: the name, else the address, else nobody."""
    return row.name or row.email or "anonymous"


def subject(row: Feedback) -> str:
    """The mail's subject line: the product tag, the category and who wrote it."""
    return f"[CurveStudio feedback] {row.category} — {_who(row)}"


def digest(row: Feedback) -> str:
    """The plain-text body of the owner's copy: the fields first, the message verbatim last."""
    lines = [f"Category: {row.category}"]
    if row.page:
        lines.append(f"Page: {row.page}")
    if row.name:
        lines.append(f"Name: {row.name}")
    if row.email:
        lines.append(f"Reply to: {row.email}")
    if row.user_id is not None:
        lines.append(f"Account: {row.user_id}")
    lines.append(f"Received: {to_ist_iso(row.created_at)}")
    return "\n".join(lines) + f"\n\n{row.message}\n"


def notify(session_factory: SessionFactory, feedback_id: uuid.UUID) -> None:
    """E-mail one stored row to the owner and stamp ``emailed_at`` when SMTP took it.

    Runs as a background task after the response, with its own session: the caller's
    transaction is long over, and a failure here is a logged warning only — the message is
    already stored and still answers for itself.
    """
    with session_factory() as db:
        row = db.get(Feedback, feedback_id)
        if row is None:  # deleted between the response and the task; there is nothing to send
            return
        sent = mailer.send_email(CONTACT_EMAIL, subject(row), digest(row), reply_to=row.email)
        if sent:
            row.emailed_at = utcnow()
            db.commit()
        else:
            _log.warning(
                "the owner's copy of a feedback message was not sent; the row is stored",
                extra=log_fields(feedback_id=str(row.id)),
            )
