"""T3.3 DoD: correlation + regression tables, Newey-West SE applied."""
from __future__ import annotations

import numpy as np
import pandas as pd

from fomc.evaluate import econ_valid as ev


def _synth(n=60, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-01", periods=n, freq="MS")
    score = np.linspace(0.2, 0.8, n)
    # rate driven by score: y = 2 + 3*score + small noise
    macro = pd.DataFrame(
        {
            "cpi_yoy": 1.0 + 5.0 * score + rng.normal(0, 0.05, n),
            "ppi_yoy": 0.5 + 4.0 * score + rng.normal(0, 0.05, n),
            "dgs2": 2.0 + 3.0 * score + rng.normal(0, 0.05, n),
            "dgs10": 2.5 + 2.0 * score + rng.normal(0, 0.05, n),
            "dgs20": 3.0 + 1.5 * score + rng.normal(0, 0.05, n),
        },
        index=dates,
    )
    macro.index.name = "date"
    scores = pd.DataFrame({"date": dates.astype(str), "score": score})
    return scores, macro


def test_correlations_positive():
    scores, macro = _synth()
    merged = ev.align(scores, macro)
    corr = ev.correlations(merged)
    cpi_r = corr.loc[corr.target == "cpi_yoy", "pearson_r"].iloc[0]
    assert cpi_r > 0.9
    assert (corr["n"] > 0).all()


def test_rate_regression_recovers_sign_and_has_nw_se():
    scores, macro = _synth()
    merged = ev.align(scores, macro)
    out = ev.rate_regression(merged, "dgs2", standardize=False)
    assert abs(out["beta"] - 3.0) < 0.3   # recovers slope
    assert out["beta_nw_se"] > 0          # NW SE computed
    assert "hac_lags" in out
    assert out["p"] < 0.01


def test_run_econ_validity_tables():
    scores, macro = _synth()
    res = ev.run_econ_validity(scores, macro)
    assert set(res["regressions"]["rate"]) == {"dgs2", "dgs10", "dgs20"}
    assert "beta_nw_se" in res["regressions"].columns
    assert len(res["correlations"]) == 2
