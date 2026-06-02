"""T2.4 DoD: end-to-end run on a few members -> per-member delta table."""
from __future__ import annotations

import pandas as pd

from fomc import db, run
from fomc.normalize.schema import Utterance


def _seed(dbp):
    db.init_db(dbp)
    rows = [
        # Waller getting more hawkish over time (dovish -> hawkish)
        ("Christopher Waller", "2024-01-01",
         "Disinflation is underway and we can be patient about the path of rates.", "u1"),
        ("Christopher Waller", "2024-03-01",
         "Inflation remains too high; further tightening and more work to do.", "u2"),
        # Powell mixed -> dovish
        ("Jerome Powell", "2024-02-01",
         "With disinflation underway we can be patient about easing.", "u3"),
    ]
    with db.connect(dbp) as conn:
        for sp, d, text, u in rows:
            db.upsert_utterance(conn, Utterance(speaker=sp, date=d, text=text,
                                                url=f"http://x/{u}", role="governor"))


def test_end_to_end_dictionary(tmp_path):
    dbp = tmp_path / "t.db"
    _seed(dbp)
    out = run.run_pipeline(db_path=dbp, scorer_name="dictionary",
                           out_path=tmp_path / "member_deltas.parquet")
    assert out.exists()
    df = pd.read_parquet(out)

    assert set(df["speaker"]) == {"Christopher Waller", "Jerome Powell"}
    waller = df[df.speaker == "Christopher Waller"].iloc[0]
    powell = df[df.speaker == "Jerome Powell"].iloc[0]

    # delta table has the expected columns
    for col in ("delta_vs_self", "delta_vs_origin", "velocity", "baseline_score", "n_obs"):
        assert col in df.columns

    assert waller["n_obs"] == 2
    assert waller["score"] > 0.5         # hawkish latest
    assert powell["score"] < 0.5         # dovish latest
    # Waller trending more hawkish across two obs -> positive delta_vs_self
    assert waller["delta_vs_self"] > 0


def test_scores_persisted(tmp_path):
    dbp = tmp_path / "t.db"
    _seed(dbp)
    run.run_pipeline(db_path=dbp, scorer_name="dictionary",
                     out_path=tmp_path / "out.parquet")
    with db.connect(dbp) as conn:
        n = conn.execute(
            "SELECT COUNT(*) c FROM scores WHERE scorer='dictionary'"
        ).fetchone()["c"]
    assert n == 3
