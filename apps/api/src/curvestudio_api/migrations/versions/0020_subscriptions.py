"""Razorpay subscriptions: the ``subscriptions`` and ``billing_events`` tables, ``hosted`` plan.

One row per account subscription: Razorpay's own subscription id (unique — the idempotency
anchor every webhook is matched against), its status mirrored here, the paid cycle's end,
the last payment id and whether a cancellation is waiting for the cycle's end. The account
holds at most one live subscription at a time, but old rows stay: ``user_id`` is not unique,
and deleting the account takes its rows with it. ``billing_events`` stores each webhook
delivery as it arrived, keyed by Razorpay's per-event id (unique — a redelivery inserts
nothing). The ``hosted`` plan row is seeded here because a subscription's plan override must
name a row the resolver knows (``quotas.set_plan_override`` refuses unknown names).

Revision ID: 0020
Revises: 0019
"""

import uuid
from datetime import UTC, datetime

import sqlalchemy as sa
from alembic import op
from sqlalchemy import select

revision = "0020"
down_revision = "0019"
branch_labels = None
depends_on = None

HOSTED_PLAN_ID = uuid.UUID("5e1f0057-0000-4000-8000-000000000003")
"""A fixed id, like 0006's ``free`` row, so the seed is the same row on every installation."""
HOSTED_LIMITS = {
    "max_datasets": 200,
    "max_dataset_bytes": 500_000_000,
    "max_fits": 2000,
    "max_autofits_per_day": 100,
}
_plans = sa.table(
    "plans",
    sa.column("id", sa.Uuid),
    sa.column("name", sa.String),
    sa.column("limits", sa.JSON),
    sa.column("created_at", sa.DateTime(timezone=True)),
    sa.column("updated_at", sa.DateTime(timezone=True)),
)


def _seed_hosted_plan() -> None:
    """Insert the ``hosted`` row unless it is already there (a hand-made one keeps its id)."""
    bind = op.get_bind()
    present = bind.execute(
        select(sa.func.count()).select_from(_plans).where(_plans.c.name == "hosted")
    ).scalar_one()
    if present:
        return
    now = datetime.now(UTC)
    bind.execute(
        _plans.insert().values(
            id=HOSTED_PLAN_ID, name="hosted", limits=HOSTED_LIMITS, created_at=now, updated_at=now
        )
    )


def upgrade() -> None:
    op.create_table(
        "subscriptions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("razorpay_subscription_id", sa.String(100), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("plan", sa.String(50), nullable=False),
        sa.Column("current_period_end", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_payment_id", sa.String(100), nullable=True),
        sa.Column("cancel_at_cycle_end", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_subscriptions"),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name="fk_subscriptions_user_id_users",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "razorpay_subscription_id", name="uq_subscriptions_razorpay_subscription_id"
        ),
    )
    op.create_index("ix_subscriptions_user_id", "subscriptions", ["user_id"])
    op.create_table(
        "billing_events",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("event_id", sa.String(100), nullable=False),
        sa.Column("event_type", sa.String(50), nullable=False),
        sa.Column("subscription_row_id", sa.Uuid(), nullable=True),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_billing_events"),
        sa.ForeignKeyConstraint(
            ["subscription_row_id"],
            ["subscriptions.id"],
            name="fk_billing_events_subscription_row_id_subscriptions",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("event_id", name="uq_billing_events_event_id"),
    )
    op.create_index(
        "ix_billing_events_subscription_row_id", "billing_events", ["subscription_row_id"]
    )
    _seed_hosted_plan()


def downgrade() -> None:
    op.drop_table("billing_events")
    op.drop_table("subscriptions")
    op.execute(_plans.delete().where(_plans.c.name == "hosted"))
