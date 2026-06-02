"""Time-based splits with a sealed holdout.

train   : dates <= 2019-12-31
val     : 2020-01-01 .. 2022-12-31
holdout : 2023-01-01 .. 2025-12-31   (SEALED until T4.1)

The holdout must not be read during W3. ``HoldoutSealedError`` is raised on any
attempt to access holdout rows unless ``unlock_holdout()`` was called (T4.1).

Also provides ``available_at`` to enforce point-in-time / no look-ahead: a
computation at time *t* may only see rows with date <= t.
"""
from __future__ import annotations

import logging
from datetime import date, datetime

import pandas as pd

log = logging.getLogger(__name__)

SPLIT_BOUNDS: dict[str, tuple[date | None, date | None]] = {
    "train": (None, date(2019, 12, 31)),
    "val": (date(2020, 1, 1), date(2022, 12, 31)),
    "holdout": (date(2023, 1, 1), date(2025, 12, 31)),
}

_HOLDOUT_UNLOCKED = False


class HoldoutSealedError(RuntimeError):
    """Raised when holdout data is accessed before T4.1 unlock."""


def unlock_holdout() -> None:
    """Open the holdout seal (T4.1 only). Logs loudly."""
    global _HOLDOUT_UNLOCKED
    _HOLDOUT_UNLOCKED = True
    log.warning("HOLDOUT UNSEALED — this should happen exactly once (T4.1).")


def reset_holdout_seal() -> None:
    """Re-seal (testing convenience)."""
    global _HOLDOUT_UNLOCKED
    _HOLDOUT_UNLOCKED = False


def _to_date(value) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()


def assign_split(value) -> str:
    """Map a date to its split name."""
    d = _to_date(value)
    for name, (lo, hi) in SPLIT_BOUNDS.items():
        if (lo is None or d >= lo) and (hi is None or d <= hi):
            return name
    # Beyond all bounds (e.g. future) -> treat as holdout-adjacent / unknown.
    return "holdout" if d > SPLIT_BOUNDS["val"][1] else "train"


def get_split(
    df: pd.DataFrame,
    split: str,
    date_col: str = "date",
    allow_holdout: bool = False,
) -> pd.DataFrame:
    """Return rows belonging to ``split``.

    Accessing the holdout requires either ``allow_holdout=True`` or a prior
    ``unlock_holdout()`` call; otherwise raises ``HoldoutSealedError``.
    """
    if split not in SPLIT_BOUNDS:
        raise ValueError(f"unknown split: {split}")
    if split == "holdout" and not (allow_holdout or _HOLDOUT_UNLOCKED):
        raise HoldoutSealedError(
            "holdout is sealed until T4.1; call unlock_holdout() to open it once."
        )
    mask = df[date_col].map(assign_split) == split
    return df.loc[mask].copy()


def available_at(df: pd.DataFrame, t, date_col: str = "date") -> pd.DataFrame:
    """Rows observable at time t (date <= t). Blocks look-ahead."""
    cutoff = _to_date(t)
    mask = df[date_col].map(_to_date) <= cutoff
    return df.loc[mask].copy()
