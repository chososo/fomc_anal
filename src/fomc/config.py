"""Central configuration: paths and environment loading.

Side-effects (reading .env, resolving paths) are isolated here so the rest of
the package can stay pure.
"""
from __future__ import annotations

import os
from pathlib import Path

try:  # optional at import time; only needed when secrets are used
    from dotenv import load_dotenv
except Exception:  # pragma: no cover
    load_dotenv = None


def _project_root() -> Path:
    # src/fomc/config.py -> repo root is three parents up
    return Path(__file__).resolve().parents[2]


ROOT = _project_root()


def load_env() -> None:
    """Load .env from the project root if python-dotenv is available."""
    if load_dotenv is not None:
        load_dotenv(ROOT / ".env")


def get_secret(name: str, default: str | None = None) -> str | None:
    """Fetch a secret from the environment (loading .env on first use)."""
    load_env()
    return os.environ.get(name, default)


def data_dir() -> Path:
    return Path(os.environ.get("FOMC_DATA_DIR", str(ROOT / "data")))


def raw_dir() -> Path:
    return data_dir() / "raw"


def interim_dir() -> Path:
    return data_dir() / "interim"


def processed_dir() -> Path:
    d = data_dir() / "processed"
    d.mkdir(parents=True, exist_ok=True)
    return d


def db_path() -> Path:
    return Path(os.environ.get("FOMC_DB_PATH", str(ROOT / "fomc.db")))


# Crawler etiquette (TASKS.md §1)
USER_AGENT = (
    "fomc-tone-delta/0.1 (research; contact via repo) "
    "polite-crawler; respects robots.txt"
)
MIN_REQUEST_INTERVAL_SEC = 1.0
