"""Google Earth Engine authentication helpers for TANAW ingestion."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any


class GeeAuthenticationError(RuntimeError):
    """Raised when Earth Engine cannot be initialized from local settings."""


def initialize_earth_engine(
    service_account_json_path: str | None = None,
    project: str | None = None,
) -> Any:
    """Initialize and return the lazily imported Earth Engine module.

    Local development may use an interactive ``ee.Authenticate()`` flow. CI or
    scheduled ingestion should provide both ``GEE_SERVICE_ACCOUNT_EMAIL`` and
    ``GEE_SERVICE_ACCOUNT_JSON_PATH``. No credentials are stored in source.
    """
    env_key_path = os.getenv("GEE_SERVICE_ACCOUNT_JSON_PATH", "").strip()
    key_path = env_key_path if env_key_path else service_account_json_path
    if isinstance(key_path, str) and not key_path.strip():
        key_path = None

    is_production = os.getenv("ENVIRONMENT", "").strip().lower() == "production"
    if is_production and not key_path:
        raise GeeAuthenticationError(
            "GEE_SERVICE_ACCOUNT_JSON_PATH is required in production mode; "
            "ambient credential crawling and unauthenticated fallback are disabled."
        )

    try:
        import ee
    except ImportError as exc:
        raise GeeAuthenticationError(
            "earthengine-api is not installed; install ml/requirements.txt"
        ) from exc

    email = os.getenv("GEE_SERVICE_ACCOUNT_EMAIL")
    project_name = project or os.getenv("GEE_PROJECT")

    try:
        if key_path:
            path = Path(key_path)
            if not path.is_file():
                raise GeeAuthenticationError(
                    f"GEE service-account key does not exist: {path}"
                )
            if not email:
                raise GeeAuthenticationError(
                    "GEE_SERVICE_ACCOUNT_EMAIL is required with a service-account key"
                )
            credentials = ee.ServiceAccountCredentials(email=email, key_file=str(path))
            if project_name:
                ee.Initialize(credentials=credentials, project=project_name)
            else:
                ee.Initialize(credentials=credentials)
        elif project_name:
            ee.Initialize(project=project_name)
        else:
            ee.Initialize()
    except GeeAuthenticationError:
        raise
    except Exception as exc:
        raise GeeAuthenticationError(
            "Earth Engine initialization failed; authenticate locally or configure "
            "GEE_SERVICE_ACCOUNT_EMAIL, GEE_SERVICE_ACCOUNT_JSON_PATH, and GEE_PROJECT"
        ) from exc

    return ee
