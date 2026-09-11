"""add durable processing jobs for real scene ingestion"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "b7c1f4a8e2d9"
down_revision: Union[str, None] = "a4f91c7e3d2b"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "processing_jobs",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("idempotency_key", sa.String(), nullable=False),
        sa.Column(
            "status",
            postgresql.ENUM(
                "PENDING", "PROCESSING", "COMPLETE", "FAILED",
                name="processingstatus", create_type=False,
            ),
            nullable=False,
        ),
        sa.Column("date_start", sa.String(), nullable=False),
        sa.Column("date_end", sa.String(), nullable=False),
        sa.Column("historical_date_start", sa.String(), nullable=True),
        sa.Column("historical_date_end", sa.String(), nullable=True),
        sa.Column("cloud_pct", sa.Float(), nullable=False),
        sa.Column("min_pixel_area", sa.Integer(), nullable=False),
        sa.Column("scene_id", sa.Integer(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["scene_id"], ["ndvi_scenes.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("idempotency_key"),
    )
    op.create_index("ix_processing_jobs_status", "processing_jobs", ["status"])


def downgrade() -> None:
    op.drop_index("ix_processing_jobs_status", table_name="processing_jobs")
    op.drop_table("processing_jobs")