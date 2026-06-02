"""Build per-member profiles from scored utterances.

Pure functions operate on a list of (date, score) points; a thin DB loader
gathers those points for a given scorer. ``baseline_score`` is the mean of the
first N months after appointment (or after the first observation if the
appointment date is unknown).

The qualitative ``prior_summary`` is metadata only — never numerically
compared (DESIGN.md §2).
"""
from __future__ import annotations

from datetime import date, datetime

from ..normalize.schema import MemberProfile

DEFAULT_BASELINE_MONTHS = 6


def _parse(d: str) -> date:
    return datetime.strptime(d[:10], "%Y-%m-%d").date()


def _add_months(d: date, months: int) -> date:
    m = d.month - 1 + months
    y = d.year + m // 12
    return date(y, m % 12 + 1, min(d.day, 28))


def build_score_history(points: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """Sort (date, score) points ascending by date."""
    return sorted(points, key=lambda p: _parse(p[0]))


def compute_baseline(
    history: list[tuple[str, float]],
    appointed: str | None = None,
    months: int = DEFAULT_BASELINE_MONTHS,
) -> float | None:
    """Mean score within the first ``months`` after appointment/first obs."""
    if not history:
        return None
    history = build_score_history(history)
    start = _parse(appointed) if appointed else _parse(history[0][0])
    end = _add_months(start, months)
    window = [s for d, s in history if start <= _parse(d) < end]
    if not window:
        # fall back to earliest single observation
        return history[0][1]
    return sum(window) / len(window)


def build_profile(
    speaker: str,
    points: list[tuple[str, float]],
    role: str = "other",
    appointed: str | None = None,
    prior_summary: str | None = None,
    baseline_months: int = DEFAULT_BASELINE_MONTHS,
) -> MemberProfile:
    history = build_score_history(points)
    baseline = compute_baseline(history, appointed, baseline_months)
    return MemberProfile(
        speaker=speaker,
        role=role,
        appointed=appointed,
        score_history=history,
        baseline_score=baseline,
        prior_summary=prior_summary,
    )


def load_member_points(conn, speaker: str, scorer: str) -> list[tuple[str, float]]:
    """Gather (date, document-level score) points for a member from the DB."""
    cur = conn.execute(
        """
        SELECT u.date AS date, s.score AS score
        FROM utterances u
        JOIN scores s ON s.url_hash = u.url_hash
        WHERE u.speaker = ? AND s.scorer = ? AND s.sentence_idx = -1
        ORDER BY u.date
        """,
        (speaker, scorer),
    )
    return [(r["date"], float(r["score"])) for r in cur.fetchall()]
