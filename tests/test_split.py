"""T3.1 DoD: split boundaries, holdout seal, look-ahead block."""
from __future__ import annotations

import pandas as pd
import pytest

from fomc.evaluate import split


@pytest.fixture(autouse=True)
def _reseal():
    split.reset_holdout_seal()
    yield
    split.reset_holdout_seal()


def test_split_boundaries():
    assert split.assign_split("2019-12-31") == "train"
    assert split.assign_split("2020-01-01") == "val"
    assert split.assign_split("2022-12-31") == "val"
    assert split.assign_split("2023-01-01") == "holdout"
    assert split.assign_split("2018-06-01") == "train"


def _df():
    return pd.DataFrame({
        "date": ["2018-05-01", "2021-05-01", "2024-05-01"],
        "score": [0.4, 0.5, 0.6],
    })


def test_get_split_train_val():
    df = _df()
    assert len(split.get_split(df, "train")) == 1
    assert len(split.get_split(df, "val")) == 1


def test_holdout_sealed_then_unlocked():
    df = _df()
    with pytest.raises(split.HoldoutSealedError):
        split.get_split(df, "holdout")
    split.unlock_holdout()
    out = split.get_split(df, "holdout")
    assert len(out) == 1
    assert out.iloc[0]["score"] == 0.6


def test_allow_holdout_flag():
    df = _df()
    # explicit allow bypasses the seal (used internally by T4.1 driver)
    assert len(split.get_split(df, "holdout", allow_holdout=True)) == 1


def test_look_ahead_blocked():
    df = _df()
    seen = split.available_at(df, "2021-12-31")
    assert set(seen["date"]) == {"2018-05-01", "2021-05-01"}
    assert "2024-05-01" not in set(seen["date"])
