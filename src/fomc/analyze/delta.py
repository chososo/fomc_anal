"""Tone-delta math.

Operates on a member's ``score_history`` = list of (date, score) ascending.

- delta_vs_self   : score minus trailing rolling baseline (own recent mean).
- delta_vs_origin : score minus appointment-era baseline.
- velocity        : slope (per step) of recent scores — how fast they move.

All pure. Convention: positive = becoming more hawkish.
"""
from __future__ import annotations

DEFAULT_WINDOW = 3


def _scores(history: list[tuple[str, float]]) -> list[float]:
    return [s for _, s in history]


def rolling_baseline(history: list[tuple[str, float]], window: int = DEFAULT_WINDOW) -> list[float | None]:
    """Trailing mean of up to ``window`` points *before* each point.

    The first point has no prior history -> None.
    """
    scores = _scores(history)
    out: list[float | None] = []
    for i in range(len(scores)):
        prior = scores[max(0, i - window):i]
        out.append(sum(prior) / len(prior) if prior else None)
    return out


def delta_vs_self(
    history: list[tuple[str, float]], window: int = DEFAULT_WINDOW
) -> list[tuple[str, float | None]]:
    base = rolling_baseline(history, window)
    return [
        (history[i][0], (history[i][1] - base[i]) if base[i] is not None else None)
        for i in range(len(history))
    ]


def delta_vs_origin(
    history: list[tuple[str, float]], origin_baseline: float | None
) -> list[tuple[str, float | None]]:
    if origin_baseline is None:
        return [(d, None) for d, _ in history]
    return [(d, s - origin_baseline) for d, s in history]


def _slope(values: list[float]) -> float:
    """Least-squares slope of ``values`` against index 0..n-1."""
    n = len(values)
    if n < 2:
        return 0.0
    xs = list(range(n))
    mx = sum(xs) / n
    my = sum(values) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, values, strict=True))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


def velocity(history: list[tuple[str, float]], window: int = DEFAULT_WINDOW) -> float:
    """Slope of the last ``window`` scores (per step). 0 if too few points."""
    scores = _scores(history)[-window:]
    return _slope(scores)


def latest_deltas(
    history: list[tuple[str, float]],
    origin_baseline: float | None,
    window: int = DEFAULT_WINDOW,
) -> dict[str, float | None]:
    """Convenience summary for the most recent observation."""
    if not history:
        return {"date": None, "score": None, "delta_vs_self": None,
                "delta_vs_origin": None, "velocity": None}
    dvs = delta_vs_self(history, window)[-1][1]
    dvo = delta_vs_origin(history, origin_baseline)[-1][1]
    return {
        "date": history[-1][0],
        "score": history[-1][1],
        "delta_vs_self": dvs,
        "delta_vs_origin": dvo,
        "velocity": velocity(history, window),
    }
