"""Multiple-comparison correction (Benjamini-Hochberg FDR) + benchmark gate.

The family size ``m`` comes from PREREGISTRATION.md and may exceed the number
of p-values actually passed in (tests you committed to but report a subset of);
pass it explicitly via ``family_size``.

The benchmark gate decides whether the primary signal (per-member delta) beats
its benchmarks (absolute score / dictionary / meeting-level aggregate delta).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd


def benjamini_hochberg(
    pvalues: Sequence[float], q: float = 0.10, family_size: int | None = None
) -> dict[str, object]:
    """Return BH-FDR decisions.

    Returns dict with:
      - reject: list[bool] aligned to input order
      - threshold: the largest p-value that is significant (or 0.0)
      - m: family size used
    """
    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    m = family_size if family_size is not None else n
    if n == 0:
        return {"reject": [], "threshold": 0.0, "m": m}

    order = np.argsort(p)
    ranked = p[order]
    crit = (np.arange(1, n + 1) / m) * q
    passed = ranked <= crit
    if passed.any():
        kmax = np.max(np.where(passed)[0])  # largest index passing
        threshold = ranked[kmax]
    else:
        threshold = 0.0
    reject_sorted = ranked <= threshold if threshold > 0 else np.zeros(n, dtype=bool)

    reject = np.zeros(n, dtype=bool)
    reject[order] = reject_sorted
    return {"reject": reject.tolist(), "threshold": float(threshold), "m": m}


def bh_table(
    df: pd.DataFrame, p_col: str = "p", alpha: float = 0.05,
    q: float = 0.10, family_size: int | None = None,
) -> pd.DataFrame:
    """Add raw vs BH-corrected significance columns to a results table."""
    out = df.copy()
    out["significant_raw"] = out[p_col] < alpha
    bh = benjamini_hochberg(out[p_col].tolist(), q=q, family_size=family_size)
    out["significant_bh"] = bh["reject"]
    out.attrs["bh_threshold"] = bh["threshold"]
    out.attrs["bh_m"] = bh["m"]
    return out


def benchmark_gate(
    primary: float, benchmarks: Mapping[str, float], higher_is_better: bool = True,
) -> dict[str, object]:
    """Does the primary signal beat *every* benchmark?

    Returns dict with pass flag, the gap to the strongest benchmark, and a
    per-benchmark comparison.
    """
    comparisons = {}
    beats_all = True
    for name, val in benchmarks.items():
        beats = primary > val if higher_is_better else primary < val
        comparisons[name] = {"benchmark": val, "beats": bool(beats)}
        beats_all = beats_all and beats
    if benchmarks:
        strongest = (max if higher_is_better else min)(benchmarks.values())
        gap = (primary - strongest) if higher_is_better else (strongest - primary)
    else:
        gap = float("nan")
    return {"passed": bool(beats_all), "primary": primary, "gap": gap,
            "comparisons": comparisons}


def gate_table(
    primary: float, benchmarks: Mapping[str, float], higher_is_better: bool = True,
) -> pd.DataFrame:
    g = benchmark_gate(primary, benchmarks, higher_is_better)
    rows = [{"signal": "primary (member delta)", "value": primary, "is_benchmark": False,
             "beats": None}]
    for name, c in g["comparisons"].items():
        rows.append({"signal": name, "value": c["benchmark"], "is_benchmark": True,
                     "beats": c["beats"]})
    tbl = pd.DataFrame(rows)
    tbl.attrs["gate_passed"] = g["passed"]
    tbl.attrs["gap"] = g["gap"]
    return tbl
