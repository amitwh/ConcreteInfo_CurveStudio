"""The subscription tables: one account's Razorpay subscription and the webhook events.

``subscriptions`` is the state of what the account bought (Razorpay's own status mirrored
here, the period Razorpay last confirmed and whether a cancellation is waiting for the cycle's
end); ``billing_events`` is the log of what Razorpay told us, one row per delivered event.
"""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import JSON, ForeignKey, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from curvestudio_api.db import UtcDateTime
from curvestudio_api.orm import Base, Timestamps


class Subscription(Timestamps, Base):
    """One account's Razorpay subscription (``modules/billing/service.py``).

    ``razorpay_subscription_id`` is Razorpay's ``sub_...`` id and is unique: it is the
    idempotency anchor a webhook's payload is matched against. ``status`` mirrors Razorpay's
    own value (``created``, ``authenticated``, ``active``, ``pending``, ``halted``,
    ``cancelled``, ``completed``, ``expired``); ``current_period_end`` is when the paid cycle
    Razorpay last confirmed ends, ``None`` until the first one starts. Deleting the account
    takes its subscription with it.
    """

    __tablename__ = "subscriptions"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    razorpay_subscription_id: Mapped[str] = mapped_column(String(100), unique=True)
    status: Mapped[str] = mapped_column(String(20))
    plan: Mapped[str] = mapped_column(String(50), default="hosted")
    current_period_end: Mapped[datetime | None] = mapped_column(UtcDateTime, default=None)
    last_payment_id: Mapped[str | None] = mapped_column(String(100), default=None)
    cancel_at_cycle_end: Mapped[bool] = mapped_column(default=False)


class BillingEvent(Timestamps, Base):
    """One webhook delivery from Razorpay, stored as it arrived (the JSON payload).

    ``event_id`` is Razorpay's per-event id (the ``X-Razorpay-Event-Id`` header) and is
    unique: the constraint is the idempotency guard, so a redelivery inserts nothing and
    changes nothing. ``subscription_row_id`` links the event to the subscription it names,
    ``None`` when no row of ours matches (such events are recorded and otherwise ignored).
    """

    __tablename__ = "billing_events"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    event_id: Mapped[str] = mapped_column(String(100), unique=True)
    event_type: Mapped[str] = mapped_column(String(50))
    subscription_row_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("subscriptions.id", ondelete="CASCADE"), index=True, default=None
    )
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
