"""Add predictive intelligence tables for threat matrix, hydrology, erosion, and micro-climate.

Revision ID: a7b3c9d1e5f2
Revises: f1a4b9c8d2e7
Create Date: 2026-11-26
"""
from typing import Sequence, Union

import geoalchemy2
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "a7b3c9d1e5f2"
down_revision: Union[str, Sequence[str], None] = "f1a4b9c8d2e7"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_TABLES = (
    "access_corridors",
    "threat_zones",
    "runoff_simulations",
    "environmental_risk_alerts",
    "microclimate_reports",
)


def _enum_type(
    name: str,
    values: tuple[str, ...],
    *,
    is_pg: bool,
) -> sa.types.TypeEngine:
    if is_pg:
        return postgresql.ENUM(*values, name=name, create_type=False)
    return sa.Enum(*values, name=name)


def _geometry_type(geometry_type: str, *, is_pg: bool) -> sa.types.TypeEngine:
    if is_pg:
        return geoalchemy2.types.Geometry(
            geometry_type=geometry_type,
            srid=4326,
            dimension=2,
            from_text="ST_GeomFromEWKT",
            name="geometry",
            nullable=False,
            spatial_index=False,
        )
    return sa.LargeBinary()


def upgrade() -> None:
    bind = op.get_bind()
    is_pg = bind is not None and bind.dialect.name == "postgresql"

    if is_pg:
        for enum_name, enum_values in (
            ("corridortype", ("HIGHWAY", "PROVINCIAL_ROAD", "LOGGING_TRAIL", "RIVER_ACCESS")),
            ("threattier", ("LOW", "MODERATE", "HIGH", "IMMINENT")),
            ("runoffrisktier", ("LOW", "MODERATE", "HIGH", "CRITICAL")),
            ("environmentalalerttype", ("EROSION_LANDSLIDE", "MICROCLIMATE_DEGRADATION")),
        ):
            postgresql.ENUM(*enum_values, name=enum_name).create(bind, checkfirst=True)

    municipality_enum = _enum_type(
        "municipality", ("NORZAGARAY", "DRT", "SAN_JOSE_DEL_MONTE"), is_pg=is_pg
    )
    alert_severity_enum = _enum_type(
        "alertseverity", ("NORMAL", "WATCH", "ELEVATED"), is_pg=is_pg
    )
    alert_status_enum = _enum_type(
        "alertstatus", ("PENDING", "NOTIFIED", "ACKNOWLEDGED"), is_pg=is_pg
    )
    corridor_type_enum = _enum_type(
        "corridortype",
        ("HIGHWAY", "PROVINCIAL_ROAD", "LOGGING_TRAIL", "RIVER_ACCESS"),
        is_pg=is_pg,
    )
    threat_tier_enum = _enum_type(
        "threattier", ("LOW", "MODERATE", "HIGH", "IMMINENT"), is_pg=is_pg
    )
    runoff_risk_tier_enum = _enum_type(
        "runoffrisktier", ("LOW", "MODERATE", "HIGH", "CRITICAL"), is_pg=is_pg
    )
    env_alert_type_enum = _enum_type(
        "environmentalalerttype",
        ("EROSION_LANDSLIDE", "MICROCLIMATE_DEGRADATION"),
        is_pg=is_pg,
    )

    op.create_table(
        "access_corridors",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("corridor_type", corridor_type_enum, nullable=False),
        sa.Column("municipality", municipality_enum, nullable=True),
        sa.Column("access_weight", sa.Float(), nullable=False),
        sa.Column(
            "geometry",
            _geometry_type("LINESTRING", is_pg=is_pg),
            nullable=False,
        ),
        sa.Column("source", sa.String(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("name"),
    )
    op.create_index(
        "ix_access_corridors_corridor_type",
        "access_corridors",
        ["corridor_type"],
        unique=False,
    )
    op.create_index(
        "ix_access_corridors_municipality",
        "access_corridors",
        ["municipality"],
        unique=False,
    )

    op.create_table(
        "threat_zones",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("cell_id", sa.String(), nullable=False),
        sa.Column("cell_size_m", sa.Integer(), nullable=False),
        sa.Column("municipality", municipality_enum, nullable=True),
        sa.Column(
            "geometry",
            _geometry_type("POLYGON", is_pg=is_pg),
            nullable=False,
        ),
        sa.Column("centroid_lat", sa.Float(), nullable=False),
        sa.Column("centroid_lon", sa.Float(), nullable=False),
        sa.Column("threat_score", sa.Float(), nullable=False),
        sa.Column("threat_tier", threat_tier_enum, nullable=False),
        sa.Column("road_proximity_score", sa.Float(), nullable=False),
        sa.Column("clearing_proximity_score", sa.Float(), nullable=False),
        sa.Column("slope_accessibility_score", sa.Float(), nullable=False),
        sa.Column("edge_thinning_score", sa.Float(), nullable=False),
        sa.Column("distance_to_road_m", sa.Float(), nullable=True),
        sa.Column("distance_to_clearing_m", sa.Float(), nullable=True),
        sa.Column("slope_deg", sa.Float(), nullable=True),
        sa.Column("dominant_driver", sa.String(), nullable=False),
        sa.Column("model_version", sa.String(), nullable=False),
        sa.Column("computed_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("cell_id", "cell_size_m", name="uq_threat_zones_cell_size"),
    )
    op.create_index("ix_threat_zones_cell_id", "threat_zones", ["cell_id"], unique=False)
    op.create_index("ix_threat_zones_cell_size_m", "threat_zones", ["cell_size_m"], unique=False)
    op.create_index("ix_threat_zones_municipality", "threat_zones", ["municipality"], unique=False)
    op.create_index("ix_threat_zones_threat_score", "threat_zones", ["threat_score"], unique=False)
    op.create_index("ix_threat_zones_threat_tier", "threat_zones", ["threat_tier"], unique=False)
    op.create_index("ix_threat_zones_computed_at", "threat_zones", ["computed_at"], unique=False)

    op.create_table(
        "runoff_simulations",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("event_id", sa.Integer(), nullable=False),
        sa.Column("municipality", municipality_enum, nullable=False),
        sa.Column("scenario_name", sa.String(), nullable=False),
        sa.Column("rainfall_mm", sa.Float(), nullable=False),
        sa.Column("duration_hours", sa.Float(), nullable=False),
        sa.Column("antecedent_rain_7d_mm", sa.Float(), nullable=True),
        sa.Column("slope_deg", sa.Float(), nullable=False),
        sa.Column("slope_estimated", sa.Boolean(), nullable=False),
        sa.Column("hectares_affected", sa.Float(), nullable=False),
        sa.Column("canopy_cover_pre", sa.Float(), nullable=False),
        sa.Column("canopy_cover_post", sa.Float(), nullable=False),
        sa.Column("mannings_n_pre", sa.Float(), nullable=False),
        sa.Column("mannings_n_post", sa.Float(), nullable=False),
        sa.Column("curve_number_pre", sa.Float(), nullable=False),
        sa.Column("curve_number_post", sa.Float(), nullable=False),
        sa.Column("velocity_pre_ms", sa.Float(), nullable=False),
        sa.Column("velocity_post_ms", sa.Float(), nullable=False),
        sa.Column("time_of_concentration_pre_min", sa.Float(), nullable=False),
        sa.Column("time_of_concentration_post_min", sa.Float(), nullable=False),
        sa.Column("runoff_volume_pre_m3", sa.Float(), nullable=False),
        sa.Column("runoff_volume_post_m3", sa.Float(), nullable=False),
        sa.Column("flood_volume_delta_m3", sa.Float(), nullable=False),
        sa.Column("peak_discharge_pre_m3s", sa.Float(), nullable=False),
        sa.Column("peak_discharge_post_m3s", sa.Float(), nullable=False),
        sa.Column("peak_discharge_delta_m3s", sa.Float(), nullable=False),
        sa.Column("risk_tier", runoff_risk_tier_enum, nullable=False),
        sa.Column("downstream_dam", sa.String(), nullable=False),
        sa.Column("distance_to_dam_km", sa.Float(), nullable=False),
        sa.Column("downstream_barangays", sa.JSON(), nullable=False),
        sa.Column(
            "geometry",
            _geometry_type("POLYGON", is_pg=is_pg),
            nullable=False,
        ),
        sa.Column("flow_path_geojson", sa.JSON(), nullable=True),
        sa.Column("triggered_by", sa.String(), nullable=False),
        sa.Column("computed_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["event_id"], ["degradation_events.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("event_id", "scenario_name", name="uq_runoff_sim_event_scenario"),
    )
    op.create_index("ix_runoff_simulations_event_id", "runoff_simulations", ["event_id"], unique=False)
    op.create_index("ix_runoff_simulations_municipality", "runoff_simulations", ["municipality"], unique=False)
    op.create_index(
        "ix_runoff_simulations_flood_volume_delta_m3",
        "runoff_simulations",
        ["flood_volume_delta_m3"],
        unique=False,
    )
    op.create_index("ix_runoff_simulations_risk_tier", "runoff_simulations", ["risk_tier"], unique=False)

    op.create_table(
        "environmental_risk_alerts",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("event_id", sa.Integer(), nullable=False),
        sa.Column("alert_id", sa.Integer(), nullable=True),
        sa.Column("alert_type", env_alert_type_enum, nullable=False),
        sa.Column("municipality", municipality_enum, nullable=False),
        sa.Column("severity", alert_severity_enum, nullable=False),
        sa.Column("risk_level", sa.String(), nullable=False),
        sa.Column("status", alert_status_enum, nullable=False),
        sa.Column("slope_deg", sa.Float(), nullable=False),
        sa.Column("hectares_lost", sa.Float(), nullable=False),
        sa.Column("ndvi_delta", sa.Float(), nullable=False),
        sa.Column("rainfall_7d_mm", sa.Float(), nullable=True),
        sa.Column("landslide_susceptibility_index", sa.Float(), nullable=False),
        sa.Column("soil_loss_t_ha_yr", sa.Float(), nullable=False),
        sa.Column("title", sa.String(), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("recommended_actions", sa.JSON(), nullable=False),
        sa.Column(
            "geometry",
            _geometry_type("POLYGON", is_pg=is_pg),
            nullable=False,
        ),
        sa.Column("generated_at", sa.DateTime(), nullable=False),
        sa.Column("acknowledged_at", sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(["event_id"], ["degradation_events.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["alert_id"], ["alerts.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("event_id", "alert_type", name="uq_env_risk_alert_event_type"),
    )
    op.create_index("ix_environmental_risk_alerts_event_id", "environmental_risk_alerts", ["event_id"], unique=False)
    op.create_index("ix_environmental_risk_alerts_alert_id", "environmental_risk_alerts", ["alert_id"], unique=False)
    op.create_index("ix_environmental_risk_alerts_alert_type", "environmental_risk_alerts", ["alert_type"], unique=False)
    op.create_index("ix_environmental_risk_alerts_municipality", "environmental_risk_alerts", ["municipality"], unique=False)
    op.create_index("ix_environmental_risk_alerts_severity", "environmental_risk_alerts", ["severity"], unique=False)
    op.create_index("ix_environmental_risk_alerts_status", "environmental_risk_alerts", ["status"], unique=False)
    op.create_index("ix_environmental_risk_alerts_generated_at", "environmental_risk_alerts", ["generated_at"], unique=False)

    op.create_table(
        "microclimate_reports",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("cluster_hash", sa.String(), nullable=False),
        sa.Column("municipality", municipality_enum, nullable=False),
        sa.Column(
            "geometry",
            _geometry_type("GEOMETRY", is_pg=is_pg),
            nullable=False,
        ),
        sa.Column("event_ids", sa.JSON(), nullable=False),
        sa.Column("event_count", sa.Integer(), nullable=False),
        sa.Column("total_hectares_lost", sa.Float(), nullable=False),
        sa.Column("persistence_days", sa.Float(), nullable=False),
        sa.Column("qualification_basis", sa.String(), nullable=False),
        sa.Column("first_detected_at", sa.DateTime(), nullable=False),
        sa.Column("last_detected_at", sa.DateTime(), nullable=False),
        sa.Column("mean_ndvi_before", sa.Float(), nullable=False),
        sa.Column("mean_ndvi_after", sa.Float(), nullable=False),
        sa.Column("mean_ndvi_delta", sa.Float(), nullable=False),
        sa.Column("emissivity_before", sa.Float(), nullable=False),
        sa.Column("emissivity_after", sa.Float(), nullable=False),
        sa.Column("baseline_lst_c", sa.Float(), nullable=False),
        sa.Column("observed_lst_c", sa.Float(), nullable=False),
        sa.Column("lst_increase_c", sa.Float(), nullable=False),
        sa.Column("thermal_source", sa.String(), nullable=False),
        sa.Column("fire_thermal_co_occurrence", sa.Boolean(), nullable=False),
        sa.Column("severity", alert_severity_enum, nullable=False),
        sa.Column("degradation_tier", sa.String(), nullable=False),
        sa.Column("title", sa.String(), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("metrics_json", sa.JSON(), nullable=True),
        sa.Column("generated_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("cluster_hash"),
    )
    op.create_index("ix_microclimate_reports_municipality", "microclimate_reports", ["municipality"], unique=False)
    op.create_index("ix_microclimate_reports_lst_increase_c", "microclimate_reports", ["lst_increase_c"], unique=False)
    op.create_index("ix_microclimate_reports_severity", "microclimate_reports", ["severity"], unique=False)
    op.create_index("ix_microclimate_reports_generated_at", "microclimate_reports", ["generated_at"], unique=False)

    if is_pg:
        for tbl in _TABLES:
            op.execute(f"CREATE INDEX IF NOT EXISTS idx_{tbl}_geometry ON {tbl} USING GIST (geometry)")


def downgrade() -> None:
    bind = op.get_bind()
    is_pg = bind is not None and bind.dialect.name == "postgresql"

    if is_pg:
        for tbl in reversed(_TABLES):
            op.execute(f"DROP INDEX IF EXISTS idx_{tbl}_geometry")

    op.drop_index("ix_microclimate_reports_generated_at", table_name="microclimate_reports")
    op.drop_index("ix_microclimate_reports_severity", table_name="microclimate_reports")
    op.drop_index("ix_microclimate_reports_lst_increase_c", table_name="microclimate_reports")
    op.drop_index("ix_microclimate_reports_municipality", table_name="microclimate_reports")
    op.drop_table("microclimate_reports")

    op.drop_index("ix_environmental_risk_alerts_generated_at", table_name="environmental_risk_alerts")
    op.drop_index("ix_environmental_risk_alerts_status", table_name="environmental_risk_alerts")
    op.drop_index("ix_environmental_risk_alerts_severity", table_name="environmental_risk_alerts")
    op.drop_index("ix_environmental_risk_alerts_municipality", table_name="environmental_risk_alerts")
    op.drop_index("ix_environmental_risk_alerts_alert_type", table_name="environmental_risk_alerts")
    op.drop_index("ix_environmental_risk_alerts_alert_id", table_name="environmental_risk_alerts")
    op.drop_index("ix_environmental_risk_alerts_event_id", table_name="environmental_risk_alerts")
    op.drop_table("environmental_risk_alerts")

    op.drop_index("ix_runoff_simulations_risk_tier", table_name="runoff_simulations")
    op.drop_index("ix_runoff_simulations_flood_volume_delta_m3", table_name="runoff_simulations")
    op.drop_index("ix_runoff_simulations_municipality", table_name="runoff_simulations")
    op.drop_index("ix_runoff_simulations_event_id", table_name="runoff_simulations")
    op.drop_table("runoff_simulations")

    op.drop_index("ix_threat_zones_computed_at", table_name="threat_zones")
    op.drop_index("ix_threat_zones_threat_tier", table_name="threat_zones")
    op.drop_index("ix_threat_zones_threat_score", table_name="threat_zones")
    op.drop_index("ix_threat_zones_municipality", table_name="threat_zones")
    op.drop_index("ix_threat_zones_cell_size_m", table_name="threat_zones")
    op.drop_index("ix_threat_zones_cell_id", table_name="threat_zones")
    op.drop_table("threat_zones")

    op.drop_index("ix_access_corridors_municipality", table_name="access_corridors")
    op.drop_index("ix_access_corridors_corridor_type", table_name="access_corridors")
    op.drop_table("access_corridors")

    if is_pg:
        op.execute(
            "DROP TYPE IF EXISTS environmentalalerttype, runoffrisktier, threattier, corridortype"
        )
