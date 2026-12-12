"""Count stored fits and Auto-fit runs against the bytes quota.

The bytes quota counted only dataset payloads and stored statistical results, so a fit's
bundle and an Auto-fit run's result could grow past the plan limit unrecorded — a million
rows times up to two thousand fits. Each row now carries the serialised size of what it
stores; existing rows are backfilled from their JSON (as the dialect measures text).

Revision ID: 0019
Revises: 0018
"""

import sqlalchemy as sa
from alembic import op

revision = "0019"
down_revision = "0018"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("fits", sa.Column("size_bytes", sa.Integer(), nullable=False, server_default="0"))
    op.add_column(
        "autofits", sa.Column("size_bytes", sa.Integer(), nullable=False, server_default="0")
    )
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("UPDATE fits SET size_bytes = octet_length(bundle::text)")
        op.execute("UPDATE autofits SET size_bytes = octet_length(result::text)")
    else:  # SQLite (tests) measures text in characters; a close upper bound for UTF-8 JSON
        op.execute("UPDATE fits SET size_bytes = length(CAST(bundle AS TEXT))")
        op.execute("UPDATE autofits SET size_bytes = length(CAST(result AS TEXT))")


def downgrade() -> None:
    op.drop_column("autofits", "size_bytes")
    op.drop_column("fits", "size_bytes")
