"""T2.2 DoD: build a profile for one member; baseline computed correctly."""
from __future__ import annotations

from fomc.analyze import profile


def test_score_history_sorted():
    pts = [("2024-03-01", 0.6), ("2024-01-01", 0.4), ("2024-02-01", 0.5)]
    hist = profile.build_score_history(pts)
    assert [d for d, _ in hist] == ["2024-01-01", "2024-02-01", "2024-03-01"]


def test_baseline_within_window():
    # appointed Jan 2024; first 6 months -> Jan..Jun. Later points excluded.
    pts = [
        ("2024-01-15", 0.4),
        ("2024-03-15", 0.6),  # mean of these two = 0.5
        ("2024-09-15", 0.9),  # outside 6-month window
    ]
    base = profile.compute_baseline(pts, appointed="2024-01-01", months=6)
    assert abs(base - 0.5) < 1e-9


def test_baseline_no_appointment_uses_first_obs():
    pts = [("2022-05-01", 0.7), ("2022-06-01", 0.5)]
    base = profile.compute_baseline(pts, appointed=None, months=6)
    assert abs(base - 0.6) < 1e-9


def test_build_profile():
    pts = [("2024-01-10", 0.55), ("2024-02-10", 0.65)]
    prof = profile.build_profile(
        "Christopher Waller", pts, role="governor",
        appointed="2024-01-01", prior_summary="hawkish-leaning academic",
    )
    assert prof.speaker == "Christopher Waller"
    assert prof.role == "governor"
    assert len(prof.score_history) == 2
    assert prof.baseline_score is not None
    assert prof.prior_summary == "hawkish-leaning academic"


def test_load_member_points(tmp_path):
    from fomc import db
    from fomc.normalize.schema import Utterance

    dbp = tmp_path / "t.db"
    db.init_db(dbp)
    with db.connect(dbp) as conn:
        for i, (d, sc) in enumerate([("2024-01-01", 0.4), ("2024-02-01", 0.6)]):
            u = Utterance(speaker="Powell", date=d, text="x", url=f"http://a{i}")
            db.upsert_utterance(conn, u)
            db.upsert_score(conn, u.url_hash, "gpt-judge", sc)
        pts = profile.load_member_points(conn, "Powell", "gpt-judge")
    assert pts == [("2024-01-01", 0.4), ("2024-02-01", 0.6)]
