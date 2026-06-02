"""Economic validity.

Two checks:
1. Correlation of tone scores with CPI/PPI YoY (Pearson + Spearman).
2. Rate regression  y = alpha + beta * s_tilde + eps  with Newey-West (HAC)
   standard errors, for the 2/10/20-year Treasury yields.

``s_tilde`` is the standardized (z-scored) tone series. HAC lag length defaults
to a rule-of-thumb floor(4*(n/100)^(2/9)).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

RATE_COLS = ("dgs2", "dgs10", "dgs20")
INFLATION_COLS = ("cpi_yoy", "ppi_yoy")


def align(scores: pd.DataFrame, macro: pd.DataFrame, score_col: str = "score",
          date_col: str = "date") -> pd.DataFrame:
    """Merge a (date, score) frame with the macro frame on date (as-of join).

    Both are sorted by date; macro values are taken as the most recent
    observation at/before each score date (no look-ahead).
    """
    s = scores[[date_col, score_col]].copy()
    s[date_col] = pd.to_datetime(s[date_col])
    s = s.sort_values(date_col)

    m = macro.copy()
    m.index = pd.to_datetime(m.index)
    m = m.sort_index().reset_index().rename(columns={m.index.name or "index": date_col})
    m[date_col] = pd.to_datetime(m[date_col])

    merged = pd.merge_asof(s, m, on=date_col, direction="backward")
    return merged


def correlations(
    merged: pd.DataFrame, score_col: str = "score",
    targets: tuple[str, ...] = INFLATION_COLS,
) -> pd.DataFrame:
    rows = []
    for tgt in targets:
        if tgt not in merged.columns:
            continue
        sub = merged[[score_col, tgt]].dropna()
        if len(sub) < 3:
            rows.append({"target": tgt, "pearson_r": np.nan, "pearson_p": np.nan,
                         "spearman_r": np.nan, "spearman_p": np.nan, "n": len(sub)})
            continue
        pr, pp = stats.pearsonr(sub[score_col], sub[tgt])
        sr, sp = stats.spearmanr(sub[score_col], sub[tgt])
        rows.append({"target": tgt, "pearson_r": pr, "pearson_p": pp,
                     "spearman_r": sr, "spearman_p": sp, "n": len(sub)})
    return pd.DataFrame(rows)


def _hac_lags(n: int) -> int:
    return max(1, int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0))))


def rate_regression(
    merged: pd.DataFrame, rate_col: str, score_col: str = "score",
    standardize: bool = True, maxlags: int | None = None,
) -> dict[str, float]:
    """OLS y = a + b*s_tilde with Newey-West (HAC) SE on beta."""
    import statsmodels.api as sm

    sub = merged[[score_col, rate_col]].dropna()
    n = len(sub)
    if n < 3:
        return {"rate": rate_col, "alpha": np.nan, "beta": np.nan,
                "beta_nw_se": np.nan, "t": np.nan, "p": np.nan, "n": n}
    s = sub[score_col].to_numpy(dtype=float)
    if standardize and s.std() > 0:
        s = (s - s.mean()) / s.std()
    X = sm.add_constant(s)
    y = sub[rate_col].to_numpy(dtype=float)
    lags = maxlags if maxlags is not None else _hac_lags(n)
    res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {
        "rate": rate_col,
        "alpha": float(res.params[0]),
        "beta": float(res.params[1]),
        "beta_nw_se": float(res.bse[1]),
        "t": float(res.tvalues[1]),
        "p": float(res.pvalues[1]),
        "n": n,
        "hac_lags": lags,
    }


def run_econ_validity(
    scores: pd.DataFrame, macro: pd.DataFrame, score_col: str = "score",
) -> dict[str, pd.DataFrame]:
    """Return {'correlations': df, 'regressions': df}."""
    merged = align(scores, macro, score_col=score_col)
    corr = correlations(merged, score_col=score_col)
    regs = [rate_regression(merged, rc, score_col=score_col)
            for rc in RATE_COLS if rc in merged.columns]
    return {"correlations": corr, "regressions": pd.DataFrame(regs)}
