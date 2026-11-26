"""Export reviewer-verified degradation detections for active-learning retraining."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

ML_ROOT = Path(__file__).resolve().parent
REPO_ROOT = ML_ROOT.parent
BACKEND_ROOT = REPO_ROOT / "backend"

for _path in (BACKEND_ROOT, ML_ROOT):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

DEFAULT_OUTPUT_PATH = ML_ROOT / "data" / "raw" / "training" / "verified_angat_feedback.csv"


def run_export(output_path: str | Path = DEFAULT_OUTPUT_PATH, *, db: Any | None = None) -> dict[str, Any]:
    """Open a DB session if needed and export verified feedback rows to CSV."""
    from app.db.session import SessionLocal
    from app.services.feedback_export import export_verified_feedback

    owns_session = db is None
    session = db if db is not None else SessionLocal()
    try:
        return export_verified_feedback(session, output_path)
    finally:
        if owns_session:
            session.close()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_PATH,
        type=Path,
        help="Destination CSV path for reviewer-verified feedback features.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    summary = run_export(args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
