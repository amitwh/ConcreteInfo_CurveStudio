"""Access-token revocation: ``users.tokens_valid_after``.

An access token whose ``iat`` is at or before this instant is refused, so a password reset,
password change or "sign out everywhere" kills already-issued access tokens before their
15-minute lifetime ends. Refresh tokens are revoked separately
(``refresh_tokens.revoked_at``). Existing rows are NULL: no cutoff has been set.

Revision ID: 0022
Revises: 0021
"""

import sqlalchemy as sa
from alembic import op

revision = "0022"
down_revision = "0021"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "users", sa.Column("tokens_valid_after", sa.DateTime(timezone=True), nullable=True)
    )


def downgrade() -> None:
    # SQLite needs a table rebuild to drop a column; batch mode does it portably. Drop and
    # restore the functional unique index so the rebuild does not lose it (as in 0007).
    op.drop_index("uq_users_email_lower", table_name="users")
    with op.batch_alter_table("users") as batch:
        batch.drop_column("tokens_valid_after")
    op.create_index("uq_users_email_lower", "users", [sa.text("lower(email)")], unique=True)
