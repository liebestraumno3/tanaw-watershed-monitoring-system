from fastapi import APIRouter

from app.schemas.public import AboutOut, DataSourceItem

router = APIRouter()


@router.get("/about", response_model=AboutOut)
def get_about():
    data_sources = [
        DataSourceItem(
            name="Sentinel-2 SR Harmonized (Google Earth Engine)",
            description=(
                "10 m multispectral surface reflectance from ESA Copernicus, "
                "accessed via GEE collection COPERNICUS/S2_SR_HARMONIZED with SCL cloud masking. "
                "Primary sensor for bi-temporal NDVI and spectral change detection."
            ),
            url="https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED",
        ),
        DataSourceItem(
            name="Landsat 8-9 Collection 2 Level-2 (Google Earth Engine)",
            description=(
                "30 m surface reflectance and thermal band (ST_B10) used as a monsoon fallback "
                "and for micro-climate Land Surface Temperature analysis."
            ),
            url="https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC09_C02_T1_L2",
        ),
        DataSourceItem(
            name="Angat, Ipo & Bustos Dam Levels — DOST-PAGASA / NWRB",
            description=(
                "Public dam-level bulletins ingested via scheduled PAGASA telemetry polling "
                "and manual entry with source URLs preserved for full traceability."
            ),
            url="https://pagasa.dost.gov.ph/flood#dam-information",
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
                "Proclaimed Angat Watershed polygon (Proc. No. 391, s. 1968 / Proc. No. 712, s. 1991) "
                "stored in PostGIS with SRID 4326 for watershed clipping and municipal routing."
            ),
            url="https://namria.gov.ph/",
        ),
        DataSourceItem(
            name="Global Forest Change Benchmark — Hansen / UMD / GFW",
            description=(
                "External satellite-derived annual tree-cover loss reference used as an "
                "independent precision/recall benchmark for Angat Watershed evaluation."
            ),
            url="https://www.globalforestwatch.org/",
        ),
    ]

    return AboutOut(
        title="TANAW — Angat Watershed Degradation & Flood Correlation Monitor",
        system_description=(
            "A satellite-based decision-support system that fuses Sentinel-2/Landsat bi-temporal "
            "change detection, a calibrated Random Forest + rule-based detector, hydrological "
            "runoff simulation, erosion/micro-climate modeling, and dam-level / flood-report "
            "co-occurrence correlation into a role-scoped PDRRMO / MDRRMO / DENR dashboard."
        ),
        version="0.1.1",
        data_sources=data_sources,
        lead_agency="Department of Environment and Natural Resources (DENR) & Bulacan PDRRMO — Provisional DENR scope pending stakeholder sign-off",
        academic_partner="Dr. Yanga's Colleges, Inc. — BS Information Technology Research Group",
        provisional_note=(
            "DENR-specific role permissions (Screen 1 login + Screen 2 header display) "
            "remain provisional per UI/UX Cheatsheet §2.2 and will be finalized once "
            "the DENR stakeholder review is complete. Current behaviour grants DENR "
            "accounts the same province-wide scope as PDRRMO."
        ),
    )
