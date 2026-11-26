"""add municipality_boundaries table for dynamic spatial LGU routing

Revision ID: c9e3a1d7f4b2
Revises: b7c1f4a8e2d9
Create Date: 2026-11-15 17:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import geoalchemy2
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "c9e3a1d7f4b2"
down_revision: Union[str, None] = "b7c1f4a8e2d9"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "municipality_boundaries",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column(
            "municipality",
            postgresql.ENUM(
                "NORZAGARAY",
                "DRT",
                "SAN_JOSE_DEL_MONTE",
                name="municipality",
                create_type=False,
            ),
            nullable=False,
        ),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column(
            "geometry",
            geoalchemy2.types.Geometry(
                geometry_type="POLYGON",
                srid=4326,
                dimension=2,
                from_text="ST_GeomFromEWKT",
                name="geometry",
                nullable=False,
            ),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_municipality_boundaries_municipality",
        "municipality_boundaries",
        ["municipality"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_municipality_boundaries_municipality", table_name="municipality_boundaries")
    op.drop_table("municipality_boundaries")
