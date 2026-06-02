"""T1.4 DoD: macro frame builds, YoY correct, missing-value validation runs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from fomc.collect import macro


def _monthly(start: str, vals: list[float]) -> pd.Series:
    idx = pd.date_range(start, periods=len(vals), freq="MS")
    return pd.Series(vals, index=idx)


def _daily(start: str, vals: list[float]) -> pd.Series:
    idx = pd.date_range(start, periods=len(vals), freq="D")
    return pd.Series(vals, index=idx)


def test_yoy_basic():
    # 13 monthly points, +10% over the year for the 13th
    vals = [100.0] * 12 + [110.0]
    s = _monthly("2020-01-01", vals)
    out = macro.yoy(s)
    assert np.isnan(out.iloc[0])
    assert abs(out.iloc[12] - 10.0) < 1e-9


def test_build_macro_frame_columns():
    raw = {
        "cpi": _monthly("2019-01-01", [100.0 + i for i in range(24)]),
        "ppi": _monthly("2019-01-01", [200.0 + i for i in range(24)]),
        "dgs2": _daily("2019-01-01", [1.0, 1.1, 1.2]),
        "dgs10": _daily("2019-01-01", [2.0, 2.1, 2.2]),
        "dgs20": _daily("2019-01-01", [2.5, 2.6, 2.7]),
    }
    frame = macro.build_macro_frame(raw)
    assert set(["cpi_yoy", "ppi_yoy", "dgs2", "dgs10", "dgs20"]).issubset(frame.columns)
    assert frame.index.name == "date"
    # after 12 months YoY is populated
    assert frame["cpi_yoy"].notna().sum() > 0


def test_validate_reports_missing():
    raw = {"cpi": _monthly("2019-01-01", [100.0 + i for i in range(13)])}
    frame = macro.build_macro_frame(raw)
    missing = macro.validate_macro_frame(frame)
    # first 12 YoY values are NaN by construction
    assert missing["cpi_yoy"] == 12
