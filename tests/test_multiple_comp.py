"""T3.4 DoD: BH-FDR before/after + benchmark gate pass/fail."""
from __future__ import annotations

import pandas as pd

from fomc.evaluate import multiple_comp as mc


def test_bh_all_reject_when_small():
    out = mc.benjamini_hochberg([0.01, 0.02, 0.03], q=0.05)
    assert out["reject"] == [True, True, True]
    assert out["m"] == 3


def test_bh_family_size_makes_stricter():
    # same p-values but a large preregistered family -> fewer rejections
    small = mc.benjamini_hochberg([0.02, 0.03], q=0.05)
    large = mc.benjamini_hochberg([0.02, 0.03], q=0.05, family_size=50)
    assert sum(small["reject"]) >= sum(large["reject"])
    assert large["m"] == 50


def test_bh_order_preserved():
    out = mc.benjamini_hochberg([0.3, 0.001, 0.2], q=0.05, family_size=3)
    # only the 0.001 should survive
    assert out["reject"] == [False, True, False]


def test_bh_table_columns():
    df = pd.DataFrame({"test": ["a", "b", "c"], "p": [0.001, 0.04, 0.6]})
    out = mc.bh_table(df, q=0.10, family_size=5)
    assert "significant_raw" in out.columns
    assert "significant_bh" in out.columns
    assert out.attrs["bh_m"] == 5


def test_benchmark_gate_pass_fail():
    g = mc.benchmark_gate(0.42, {"abs_score": 0.30, "dictionary": 0.25,
                                 "meeting_delta": 0.35})
    assert g["passed"] is True
    assert g["gap"] > 0

    g2 = mc.benchmark_gate(0.30, {"abs_score": 0.40})
    assert g2["passed"] is False


def test_gate_table():
    tbl = mc.gate_table(0.5, {"dictionary": 0.4, "abs_score": 0.45})
    assert tbl.attrs["gate_passed"] is True
    assert (tbl["is_benchmark"].sum()) == 2
