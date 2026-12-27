"""add chat summary and selected_document_ids

Revision ID: b3c9e8d21a4f
Revises: f01170c10726
Create Date: 2026-12-25 19:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "b3c9e8d21a4f"
down_revision: str | Sequence[str] | None = "f01170c10726"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add nullable summary and selected_document_ids columns to chats."""
    op.add_column("chats", sa.Column("summary", sa.Text(), nullable=True))
    op.add_column(
        "chats",
        sa.Column(
            "selected_document_ids",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
    )


def downgrade() -> None:
    """Remove summary and selected_document_ids columns from chats."""
    op.drop_column("chats", "selected_document_ids")
    op.drop_column("chats", "summary")
