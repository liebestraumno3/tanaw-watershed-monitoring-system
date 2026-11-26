"""add feature_snapshot json column to degradation_events

Revision ID: e5f9c2d4a8b1
Revises: d4e2b8f1a9c3
Create Date: 2026-11-15 22:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "e5f9c2d4a8b1"
down_revision: Union[str, None] = "d4e2b8f1a9c3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "degradation_events",
        sa.Column("feature_snapshot", sa.JSON(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("degradation_events", "feature_snapshot")
