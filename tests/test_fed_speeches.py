"""T1.6 DoD: dry-run parse of saved HTML + idempotent ingest, roster filter."""
from __future__ import annotations

from pathlib import Path

from fomc import db
from fomc.collect import fed_speeches

FIX = Path(__file__).parent / "fixtures"
WALLER_URL = "https://www.federalreserve.gov/newsevents/speech/waller20240320a.htm"


def _load():
    listing = (FIX / "speech_listing.html").read_text()
    bodies = {WALLER_URL: (FIX / "speech_waller.html").read_text()}
    return listing, bodies


def test_parse_listing_finds_items():
    listing, _ = _load()
    items = fed_speeches.parse_listing(listing)
    urls = [i["url"] for i in items]
    assert WALLER_URL in urls


def test_parse_speech_body():
    _, bodies = _load()
    body = fed_speeches.parse_speech(bodies[WALLER_URL])
    assert "Waller" in body["speaker"]
    assert "inflation" in body["text"].lower()
    assert body["date"] == "March 20, 2024"


def test_to_utterance_filters_non_roster():
    listing, bodies = _load()
    items = fed_speeches.parse_listing(listing)
    waller_item = next(i for i in items if i["url"] == WALLER_URL)
    utt = fed_speeches.to_utterance(waller_item, fed_speeches.parse_speech(bodies[WALLER_URL]))
    assert utt is not None
    assert utt.speaker == "Christopher Waller"
    assert utt.role == "governor"
    assert utt.date == "2024-03-20"

    # A non-roster regional president is dropped
    other = {"url": "x", "speaker": "President Mary Q. Public", "date": "", "title": ""}
    body = {"speaker": "President Mary Q. Public", "text": "...", "date": "", "venue": None}
    assert fed_speeches.to_utterance(other, body) is None


def test_ingest_idempotent(tmp_path):
    listing, bodies = _load()
    dbp = tmp_path / "t.db"
    n1 = fed_speeches.ingest_from_html(listing, bodies, db_path=dbp)
    n2 = fed_speeches.ingest_from_html(listing, bodies, db_path=dbp)  # rerun
    assert n1 == 1  # only Waller is eligible + has body
    assert n2 == 0  # idempotent: nothing new
    with db.connect(dbp) as conn:
        rows = db.fetch_utterances(conn)
    assert len(rows) == 1
    assert rows[0]["speaker"] == "Christopher Waller"
