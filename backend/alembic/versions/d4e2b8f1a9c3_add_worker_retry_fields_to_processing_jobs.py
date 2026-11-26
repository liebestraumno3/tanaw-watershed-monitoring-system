"""add worker retry and trigger fields to processing_jobs

Revision ID: d4e2b8f1a9c3
Revises: c9e3a1d7f4b2
Create Date: 2026-11-15 18:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "d4e2b8f1a9c3"
down_revision: Union[str, None] = "c9e3a1d7f4b2"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "processing_jobs",
        sa.Column("retry_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
    )
    op.add_column(
        "processing_jobs",
        sa.Column("max_retries", sa.Integer(), nullable=False, server_default=sa.text("3")),
    )
    op.add_column(
        "processing_jobs",
        sa.Column("started_at", sa.DateTime(), nullable=True),
    )
    op.add_column(
        "processing_jobs",
        sa.Column(
            "trigger_source",
            sa.String(),
            nullable=False,
            server_default=sa.text("'manual'"),
        ),
    )


def downgrade() -> None:
    op.drop_column("processing_jobs", "trigger_source")
    op.drop_column("processing_jobs", "started_at")
    op.drop_column("processing_jobs", "max_retries")
    op.drop_column("processing_jobs", "retry_count")
