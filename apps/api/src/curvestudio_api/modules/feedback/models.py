"""The feedback table: one row per message a user sent about the app.

Feedback outlives its author on purpose: ``user_id`` is nullable and its delete rule is
SET NULL (no cascade — the billing tables' rule is the deliberate exception, not this one),
so deleting an account keeps every message the owner has not read yet and only drops the
link to the gone account. ``ip_hash`` is the SHA-256 digest of the client address — the
raw address is never stored.
"""

import uuid
from datetime import datetime

from sqlalchemy import ForeignKey, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from curvestudio_api.db import UtcDateTime
from curvestudio_api.orm import Base, Timestamps, utcnow


class Feedback(Timestamps, Base):
    """One message about the app (``modules/feedback/service.py``).

    ``email`` and ``name`` are what the submitter typed, not their account's values — an
    anonymous visitor can leave an address for the reply, and a signed-in one may prefer a
    different one. ``page`` says where in the app the message came from. ``ip_hash`` keys
    the hourly throttle; ``emailed_at`` is when the owner's copy was handed to SMTP
    (``None`` until then, and forever when SMTP never took it).
    """

    __tablename__ = "feedback"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), default=None
    )
    email: Mapped[str | None] = mapped_column(String(254), default=None)
    name: Mapped[str | None] = mapped_column(String(100), default=None)
    category: Mapped[str] = mapped_column(String(20))
    message: Mapped[str] = mapped_column(Text)
    page: Mapped[str | None] = mapped_column(String(200), default=None)
    ip_hash: Mapped[str | None] = mapped_column(String(64), default=None)
    emailed_at: Mapped[datetime | None] = mapped_column(UtcDateTime, default=None)
    # The hourly throttle counts rows by this column, so it is the one that is indexed.
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=utcnow, index=True)
