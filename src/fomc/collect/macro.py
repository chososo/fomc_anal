"""FRED macro collector.

Pulls CPI/PPI (-> YoY) and 2/10/20y Treasury constant-maturity yields
(H.15 series) into ``data/processed/macro.parquet``.

The pure transform ``build_macro_frame`` is unit-tested; the live fetch
(``collect_macro``) requires a FRED_API_KEY and is run by the user.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from ..config import get_secret, processed_dir

log = logging.getLogger(__name__)

# FRED series ids
SERIES = {
    "cpi": "CPIAUCSL",   # CPI, all urban, index (monthly)
    "ppi": "PPIACO",     # PPI, all commodities, index (monthly)
    "dgs2": "DGS2",      # 2y Treasury CMT (daily) — H.15
    "dgs10": "DGS10",    # 10y Treasury CMT (daily) — H.15
    "dgs20": "DGS20",    # 20y Treasury CMT (daily) — H.15
}

# Columns that legitimately carry NaN (YoY warm-up; treasury non-trading days)
_YOY_COLS = ("cpi_yoy", "ppi_yoy")
_RATE_COLS = ("dgs2", "dgs10", "dgs20")


def yoy(series: pd.Series, periods: int = 12) -> pd.Series:
    """Year-over-year percent change for monthly index series."""
    return series.sort_index().pct_change(periods) * 100.0


def build_macro_frame(raw: dict[str, pd.Series]) -> pd.DataFrame:
    """Combine raw FRED series into a single date-indexed frame.

    Parameters
    ----------
    raw : mapping of {key -> pd.Series} for keys in SERIES.
    """
    cols: dict[str, pd.Series] = {}
    if "cpi" in raw:
        cols["cpi_yoy"] = yoy(raw["cpi"])
    if "ppi" in raw:
        cols["ppi_yoy"] = yoy(raw["ppi"])
    for k in ("dgs2", "dgs10", "dgs20"):
        if k in raw:
            cols[k] = raw[k].astype(float)

    frame = pd.DataFrame(cols).sort_index()
    frame.index.name = "date"
    return frame


def validate_macro_frame(frame: pd.DataFrame) -> dict[str, int]:
    """Log + return missing-value counts per column.

    YoY warm-up NaNs and treasury non-trading-day NaNs are expected; this is
    a reporting check, not a hard failure.
    """
    missing = {c: int(frame[c].isna().sum()) for c in frame.columns}
    for c, n in missing.items():
        log.info("macro column %-8s rows=%d missing=%d", c, len(frame), n)
    # Sanity: each rate column should have *some* non-null data.
    for c in _RATE_COLS:
        if c in frame.columns and frame[c].notna().sum() == 0:
            log.warning("macro column %s is entirely missing", c)
    return missing


def collect_macro(
    api_key: str | None = None,
    out_path: str | Path | None = None,
    client=None,
) -> Path:  # pragma: no cover - network IO, user-run
    """Fetch from FRED and write parquet. Returns the output path.

    ``client`` may be injected (e.g. a ``fredapi.Fred`` instance) for testing;
    otherwise one is constructed from the API key.
    """
    if client is None:
        from fredapi import Fred  # imported lazily

        key = api_key or get_secret("FRED_API_KEY")
        if not key:
            raise RuntimeError("FRED_API_KEY not set (see .env)")
        client = Fred(api_key=key)

    raw = {k: client.get_series(sid) for k, sid in SERIES.items()}
    frame = build_macro_frame(raw)
    validate_macro_frame(frame)

    out = Path(out_path) if out_path else processed_dir() / "macro.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out)
    log.info("wrote %s (%d rows, %d cols)", out, len(frame), frame.shape[1])
    return out
