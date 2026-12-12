"""The stored result's title as its own column.

The history listing needs each run's title and never the result body. Reading the title out
of the JSON result forced every row's body to load, so a user with many stored results made
the listing materialise them all. The title now lives in its own column; the body is
deferred and read only for a single result. Existing rows keep a null title and fall back
to reading their body once.

Revision ID: 0017
Revises: 0016
"""

import sqlalchemy as sa
from alembic import op

revision = "0017"
down_revision = "0016"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("stat_results", sa.Column("title", sa.String(200), nullable=True))


def downgrade() -> None:
    op.drop_column("stat_results", "title")
