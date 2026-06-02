"""T1.2 DoD: insert -> select roundtrip + url uniqueness / idempotency."""
from __future__ import annotations

from fomc import db
from fomc.normalize.schema import Utterance


def _sample(url: str = "https://fed.gov/speech/a.htm") -> Utterance:
    return Utterance(
        speaker="Jerome Powell",
        date="2024-03-20",
        text="The Committee remains attentive to inflation risks.",
        url=url,
        role="chair",
        is_voting=True,
        source_type="speech",
        venue="FOMC press conference",
        is_prepared=False,
    )


def test_insert_select_roundtrip(tmp_path):
    dbp = tmp_path / "t.db"
    db.init_db(dbp)
    utt = _sample()
    with db.connect(dbp) as conn:
        assert db.upsert_utterance(conn, utt) is True  # newly inserted
    with db.connect(dbp) as conn:
        rows = db.fetch_utterances(conn, speaker="Jerome Powell")
    assert len(rows) == 1
    back = Utterance.from_row(rows[0])
    assert back.speaker == utt.speaker
    assert back.url == utt.url
    assert back.is_voting is True
    assert back.is_prepared is False
    assert back.url_hash == utt.url_hash


def test_url_unique_dedup(tmp_path):
    dbp = tmp_path / "t.db"
    db.init_db(dbp)
    with db.connect(dbp) as conn:
        assert db.upsert_utterance(conn, _sample()) is True
        # same url -> not new, no duplicate row
        assert db.upsert_utterance(conn, _sample()) is False
        n = conn.execute("SELECT COUNT(*) AS c FROM utterances").fetchone()["c"]
    assert n == 1


def test_has_url_idempotency(tmp_path):
    dbp = tmp_path / "t.db"
    db.init_db(dbp)
    url = "https://fed.gov/speech/b.htm"
    with db.connect(dbp) as conn:
        assert db.has_url(conn, url) is False
        db.upsert_utterance(conn, _sample(url))
        assert db.has_url(conn, url) is True


def test_score_upsert(tmp_path):
    dbp = tmp_path / "t.db"
    db.init_db(dbp)
    utt = _sample()
    with db.connect(dbp) as conn:
        db.upsert_utterance(conn, utt)
        db.upsert_score(conn, utt.url_hash, "dictionary", 0.7, rationale="more hawk words")
        db.upsert_score(conn, utt.url_hash, "dictionary", 0.8)  # overwrite
        row = conn.execute(
            "SELECT score FROM scores WHERE url_hash=? AND scorer=? AND sentence_idx=-1",
            (utt.url_hash, "dictionary"),
        ).fetchone()
    assert abs(row["score"] - 0.8) < 1e-9
