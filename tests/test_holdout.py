"""T4.1 DoD: holdout opens once, produces result tables, refuses re-run."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fomc.evaluate import holdout, split


@pytest.fixture(autouse=True)
def _reseal():
    split.reset_holdout_seal()
    yield
    split.reset_holdout_seal()


def _data():
    dates = pd.date_range("2018-01-01", periods=96, freq="MS")  # spans into 2025
    score = np.linspace(0.2, 0.8, len(dates))
    macro = pd.DataFrame(
        {"cpi_yoy": 1 + 5 * score, "ppi_yoy": 0.5 + 4 * score,
         "dgs2": 2 + 3 * score, "dgs10": 2.5 + 2 * score, "dgs20": 3 + 1.5 * score},
        index=dates,
    )
    macro.index.name = "date"
    scores = pd.DataFrame({"date": dates.astype(str), "score": score})
    return scores, macro


def test_holdout_runs_once(tmp_path):
    scores, macro = _data()
    marker = tmp_path / ".holdout_opened"
    res = holdout.run_holdout_evaluation(scores, macro, marker=marker)
    assert marker.exists()
    assert "regressions" in res
    assert set(res["regressions"]["rate"]) == {"dgs2", "dgs10", "dgs20"}
    # all holdout rows are >= 2023
    assert (pd.to_datetime(res["holdout_scores"]["date"]).dt.year >= 2023).all()


def test_holdout_refuses_rerun(tmp_path):
    scores, macro = _data()
    marker = tmp_path / ".holdout_opened"
    holdout.run_holdout_evaluation(scores, macro, marker=marker)
    with pytest.raises(RuntimeError):
        holdout.run_holdout_evaluation(scores, macro, marker=marker)
    # force overrides
    res = holdout.run_holdout_evaluation(scores, macro, marker=marker, force=True)
    assert "holdout_scores" in res
