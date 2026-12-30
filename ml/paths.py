"""Locations of datasets and artifacts.

Code never hardcodes a machine-specific path. Defaults live inside the
repository; on another machine (for example Google Colab with data on Google
Drive) point these environment variables somewhere else:

- ``DRIVESAFE_DATASETS_DIR``  -> folder containing ``raw/`` and ``processed/``
- ``DRIVESAFE_ARTIFACTS_DIR`` -> folder containing ``checkpoints/``, ``exported/``, ``reports/``
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DATASETS_DIR_ENV = "DRIVESAFE_DATASETS_DIR"
ARTIFACTS_DIR_ENV = "DRIVESAFE_ARTIFACTS_DIR"


def _from_env(variable: str, default: Path) -> Path:
    value = os.environ.get(variable)
    return Path(value).expanduser().resolve() if value else default


def datasets_dir() -> Path:
    return _from_env(DATASETS_DIR_ENV, REPO_ROOT / "datasets")


def artifacts_dir() -> Path:
    return _from_env(ARTIFACTS_DIR_ENV, REPO_ROOT / "artifacts")
