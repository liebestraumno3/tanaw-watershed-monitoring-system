"""Add compound hazard co-occurrence signals and evidence image path to degradation events.

Revision ID: f1a4b9c8d2e7
Revises: e5f9c2d4a8b1
Create Date: 2026-11-15
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "f1a4b9c8d2e7"
down_revision: Union[str, Sequence[str], None] = "e5f9c2d4a8b1"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("degradation_events", sa.Column("slope_deg", sa.Float(), nullable=True))
    op.add_column("degradation_events", sa.Column("elevation_m", sa.Float(), nullable=True))
    op.add_column("degradation_events", sa.Column("rainfall_7d_mm", sa.Float(), nullable=True))
    op.add_column("degradation_events", sa.Column("rainfall_30d_mm", sa.Float(), nullable=True))
    op.add_column(
        "degradation_events",
        sa.Column("compound_hazard_score", sa.Float(), nullable=True),
    )
    op.add_column(
        "degradation_events",
        sa.Column("thermal_hotspot_detected", sa.Boolean(), nullable=True),
    )
    op.add_column(
        "degradation_events",
        sa.Column("embedding_drift_score", sa.Float(), nullable=True),
    )
    op.add_column(
        "degradation_events",
        sa.Column("evidence_image_path", sa.String(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("degradation_events", "evidence_image_path")
    op.drop_column("degradation_events", "embedding_drift_score")
    op.drop_column("degradation_events", "thermal_hotspot_detected")
    op.drop_column("degradation_events", "compound_hazard_score")
    op.drop_column("degradation_events", "rainfall_30d_mm")
    op.drop_column("degradation_events", "rainfall_7d_mm")
    op.drop_column("degradation_events", "elevation_m")
    op.drop_column("degradation_events", "slope_deg")
