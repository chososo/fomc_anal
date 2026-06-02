"""T2.3 DoD: sign + magnitude on synthetic rising/falling/flat series."""
from __future__ import annotations

from fomc.analyze import delta


def _series(vals):
    return [(f"2024-{i+1:02d}-01", v) for i, v in enumerate(vals)]


RISING = _series([0.30, 0.40, 0.50, 0.60, 0.70])
FALLING = _series([0.70, 0.60, 0.50, 0.40, 0.30])
FLAT = _series([0.50, 0.50, 0.50, 0.50, 0.50])


def test_velocity_signs():
    assert delta.velocity(RISING) > 0
    assert delta.velocity(FALLING) < 0
    assert abs(delta.velocity(FLAT)) < 1e-9


def test_delta_vs_self_signs():
    assert delta.delta_vs_self(RISING)[-1][1] > 0
    assert delta.delta_vs_self(FALLING)[-1][1] < 0
    assert abs(delta.delta_vs_self(FLAT)[-1][1]) < 1e-9
    # first point has no prior -> None
    assert delta.delta_vs_self(RISING)[0][1] is None


def test_delta_vs_self_magnitude():
    # last score 0.70, trailing window=3 mean of [0.40,0.50,0.60]=0.50 -> 0.20
    d = delta.delta_vs_self(RISING, window=3)[-1][1]
    assert abs(d - 0.20) < 1e-9


def test_delta_vs_origin():
    out = delta.delta_vs_origin(RISING, origin_baseline=0.35)
    assert abs(out[-1][1] - (0.70 - 0.35)) < 1e-9
    assert delta.delta_vs_origin(RISING, None)[-1][1] is None


def test_latest_deltas_summary():
    s = delta.latest_deltas(RISING, origin_baseline=0.35, window=3)
    assert s["date"] == "2024-05-01"
    assert s["score"] == 0.70
    assert s["delta_vs_self"] > 0
    assert s["velocity"] > 0
