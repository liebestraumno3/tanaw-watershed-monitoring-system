from fastapi import APIRouter

from app.schemas.public import AboutOut, DataSourceItem

router = APIRouter()


@router.get("/about", response_model=AboutOut)
def get_about():
    data_sources = [
        DataSourceItem(
            name="Sentinel-2 Harmonized (Google Earth Engine)",
            description=(
                "10m multispectral imagery from ESA Copernicus, "
                "accessed via GEE collection COPERNICUS/S2_HARMONIZED. "
                "Used for quarterly NDVI baselines and logging-edge GLCM textures."
            ),
            url="https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_HARMONIZED",
        ),
        DataSourceItem(
            name="Landsat 8-9 Collection 2 Tier 1",
            description=(
                "30m surface reflectance used as a historical cross-check "
                "for NDVI trends prior to 2017 where Sentinel-2 is unavailable."
            ),
            url="https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC09_C02_T1_L2",
        ),
        DataSourceItem(
            name="Angat Dam Level — National Water Resources Board (NWRB)",
            description=(
                "Public dam-level bulletins scraped/hand-entered with source URLs "
                "preserved for traceability (cheatsheet §5 source-traceability rule)."
            ),
            url="https://www.nwrb.gov.ph/",
        ),
        DataSourceItem(
            name="Flood reports — PDRRMO Bulacan / NDRRMC Situation Reports",
            description=(
                "Barangay-level incident reports linked to municipality and cross-referenced "
                "with degradation events via the 14-day co-occurrence window."
            ),
            url="https://ndrrmc.gov.ph/",
        ),
        DataSourceItem(
            name="Watershed boundary — DENR NAMRIA",
            description=(
                "Proclaimed Angat Watershed polygon referenced in the study area; "
                "stored in PostGIS with SRID 4326 for dashboard clip operations."
            ),
            url="https://namria.gov.ph/",
        ),
    ]

    return AboutOut(
        title="TANAW — Angat Watershed Degradation & Flood Correlation Monitor",
        system_description=(
            "An academic decision-support system that fuses Sentinel-2 NDVI time series, "
            "Random Forest + rule-based degradation detectors, and dam-level / flood-report "
            "co-occurrence correlation into a single PDRRMO / DENR-facing dashboard. "
            "All notification endpoints operate in simulation-only mode for the thesis scope."
        ),
        version="0.1.0",
        data_sources=data_sources,
        lead_agency="Department of Environment and Natural Resources (DENR) — Provisional partnership pending Sir Kevin interview sign-off",
        academic_partner="Bulacan State University — Computer Science Research Group",
        provisional_note=(
            "DENR-specific role permissions (Screen 1 login + Screen 2 header display) "
            "remain provisional per UI/UX Cheatsheet §2.2 and will be finalized once "
            "the DENR interview is complete. Current Screen 2 behaviour grants DENR "
            "accounts the same province-wide scope as PDRRMO."
        ),
    )
