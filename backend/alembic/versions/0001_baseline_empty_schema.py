"""Phase 1.3 baseline migration (empty schema before domain models).

Revision ID: 0001_baseline
Revises:
Create Date: 2026-12-17

"""

from collections.abc import Sequence

# revision identifiers, used by Alembic.
revision: str = "0001_baseline"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Baseline revision; no application tables created in Phase 1.3."""


def downgrade() -> None:
    """Revert baseline revision."""
