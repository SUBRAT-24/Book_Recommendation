"""
Idempotent Bootstrap Pipeline for Container & Cloud Deployment.
Ensures Goodbooks-10k raw data, processed parquet splits, SQLite database,
and all trained recommender artifacts exist before the API/UI starts.
"""
import os
import sys
from pathlib import Path

ROOT_PATH = str(Path(__file__).resolve().parent.parent)
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

from src.config import (
    BEHAVIOUR_MODEL_PATH,
    CBF_MODEL_PATH,
    CF_MODEL_PATH,
    DB_PATH,
    HYBRID_CONFIG_PATH,
    POPULARITY_MODEL_PATH,
    PROCESSED_BOOKS_PATH,
)


def artifacts_ready() -> bool:
    """Return True if all processed data, DB, and trained models are present."""
    required = [
        PROCESSED_BOOKS_PATH,
        DB_PATH,
        CF_MODEL_PATH,
        CBF_MODEL_PATH,
        POPULARITY_MODEL_PATH,
        BEHAVIOUR_MODEL_PATH,
        HYBRID_CONFIG_PATH,
    ]
    return all(os.path.exists(p) and os.path.getsize(p) > 0 for p in required)


def run_bootstrap() -> None:
    """Download data and run training phases only for missing artifacts."""
    if artifacts_ready():
        print("[Bootstrap] All datasets, SQLite DB, and model artifacts are ready.")
        return

    print("[Bootstrap] Missing artifacts detected. Running automated pipeline...")
    from src.download_data import download_dataset
    from src.prepare_data import run_pipeline
    from src.cf import run_phase_2
    from src.cbf import run_phase_3
    from src.behaviour import run_phase_4
    from src.hybrid import run_phase_5

    download_dataset()

    if not (os.path.exists(PROCESSED_BOOKS_PATH) and os.path.exists(POPULARITY_MODEL_PATH)):
        run_pipeline()

    if not os.path.exists(CF_MODEL_PATH):
        run_phase_2()

    if not os.path.exists(CBF_MODEL_PATH):
        run_phase_3()

    if not (os.path.exists(DB_PATH) and os.path.exists(BEHAVIOUR_MODEL_PATH)):
        run_phase_4()

    if not os.path.exists(HYBRID_CONFIG_PATH):
        run_phase_5()

    print("[Bootstrap] All artifacts verified and ready for serving!")


if __name__ == "__main__":
    run_bootstrap()
