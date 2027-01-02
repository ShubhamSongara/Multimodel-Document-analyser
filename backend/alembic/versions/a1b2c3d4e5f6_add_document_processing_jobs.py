"""add document_processing_jobs table for phase 12 background processing

Revision ID: a1b2c3d4e5f6
Revises: f01170c10726
Create Date: 2027-01-01 23:05:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "a1b2c3d4e5f6"
down_revision: str | Sequence[str] | None = ("f01170c10726", "b3c9e8d21a4f")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create document_processing_jobs table and indexes."""
    op.create_table(
        "document_processing_jobs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("workspace_id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("task_id", sa.String(length=128), nullable=True),
        sa.Column("job_type", sa.String(length=24), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("current_stage", sa.String(length=24), nullable=False),
        sa.Column("progress_percentage", sa.Integer(), nullable=False),
        sa.Column("attempt_count", sa.Integer(), nullable=False),
        sa.Column("max_attempts", sa.Integer(), nullable=False),
        sa.Column("idempotency_key", sa.String(length=128), nullable=False),
        sa.Column("dispatch_status", sa.String(length=24), nullable=False),
        sa.Column("dispatch_attempts", sa.Integer(), nullable=False),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("worker_hostname", sa.String(length=128), nullable=True),
        sa.Column("next_retry_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_error_code", sa.String(length=64), nullable=True),
        sa.Column("safe_error_message", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "queued_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "job_type IN ('INGEST', 'REPROCESS')",
            name="valid_processing_job_type",
        ),
        sa.CheckConstraint(
            "status IN ('QUEUED', 'RUNNING', 'RETRYING', 'COMPLETED', 'FAILED')",
            name="valid_processing_job_status",
        ),
        sa.CheckConstraint(
            "current_stage IN ("
            "'QUEUED', 'VALIDATING', 'EXTRACTING', 'CLEANING', 'CHUNKING', "
            "'EMBEDDING', 'INDEXING', 'VERIFYING', 'COMPLETED', 'FAILED', 'RETRYING'"
            ")",
            name="valid_processing_job_stage",
        ),
        sa.CheckConstraint(
            "dispatch_status IN ('PENDING', 'DISPATCHED', 'FAILED')",
            name="valid_processing_dispatch_status",
        ),
        sa.CheckConstraint(
            "progress_percentage >= 0 AND progress_percentage <= 100",
            name="valid_processing_progress_range",
        ),
        sa.CheckConstraint("attempt_count >= 0", name="processing_attempt_count_non_negative"),
        sa.CheckConstraint("max_attempts >= 1", name="processing_max_attempts_positive"),
        sa.ForeignKeyConstraint(
            ["document_id", "workspace_id", "user_id"],
            ["documents.id", "documents.workspace_id", "documents.user_id"],
            name="fk_processing_jobs_document_owner",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("idempotency_key"),
    )
    op.create_index(
        "ix_document_processing_jobs_document_id",
        "document_processing_jobs",
        ["document_id"],
    )
    op.create_index(
        "ix_document_processing_jobs_workspace_id",
        "document_processing_jobs",
        ["workspace_id"],
    )
    op.create_index(
        "ix_document_processing_jobs_user_id",
        "document_processing_jobs",
        ["user_id"],
    )
    op.create_index(
        "ix_document_processing_jobs_task_id",
        "document_processing_jobs",
        ["task_id"],
    )
    op.create_index(
        "ix_document_processing_jobs_status",
        "document_processing_jobs",
        ["status"],
    )
    op.create_index(
        "ix_document_processing_jobs_dispatch_status",
        "document_processing_jobs",
        ["dispatch_status"],
    )
    op.create_index(
        "ix_document_processing_jobs_lease_expires_at",
        "document_processing_jobs",
        ["lease_expires_at"],
    )
    op.create_index(
        "ix_document_processing_jobs_next_retry_at",
        "document_processing_jobs",
        ["next_retry_at"],
    )
    op.create_index(
        "uq_doc_active_processing_job",
        "document_processing_jobs",
        ["document_id"],
        unique=True,
        postgresql_where=sa.text("status IN ('QUEUED', 'RUNNING', 'RETRYING')"),
        sqlite_where=sa.text("status IN ('QUEUED', 'RUNNING', 'RETRYING')"),
    )


def downgrade() -> None:
    """Drop document_processing_jobs table."""
    op.drop_index("uq_doc_active_processing_job", table_name="document_processing_jobs")
    op.drop_index(
        "ix_document_processing_jobs_next_retry_at",
        table_name="document_processing_jobs",
    )
    op.drop_index(
        "ix_document_processing_jobs_lease_expires_at",
        table_name="document_processing_jobs",
    )
    op.drop_index(
        "ix_document_processing_jobs_dispatch_status",
        table_name="document_processing_jobs",
    )
    op.drop_index("ix_document_processing_jobs_status", table_name="document_processing_jobs")
    op.drop_index("ix_document_processing_jobs_task_id", table_name="document_processing_jobs")
    op.drop_index("ix_document_processing_jobs_user_id", table_name="document_processing_jobs")
    op.drop_index(
        "ix_document_processing_jobs_workspace_id",
        table_name="document_processing_jobs",
    )
    op.drop_index(
        "ix_document_processing_jobs_document_id",
        table_name="document_processing_jobs",
    )
    op.drop_table("document_processing_jobs")
