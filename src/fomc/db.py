"""SQLite persistence: schema creation + idempotent upserts.

Tables
------
utterances : one row per public statement (url UNIQUE -> dedup).
scores     : one row per (url_hash, scorer, [sentence_idx]) score.
members    : one row per FOMC member profile (speaker UNIQUE).

All writes are upserts so the pipeline can be re-run safely (idempotency).
"""
from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .config import db_path
from .normalize.schema import Utterance

SCHEMA = """
CREATE TABLE IF NOT EXISTS utterances (
    url_hash      TEXT PRIMARY KEY,
    url           TEXT UNIQUE NOT NULL,
    speaker       TEXT NOT NULL,
    role          TEXT,
    is_voting     INTEGER DEFAULT 0,
    date          TEXT NOT NULL,
    source_type   TEXT,
    venue         TEXT,
    is_prepared   INTEGER DEFAULT 1,
    text          TEXT NOT NULL,
    retrieved_at  TEXT,
    in_blackout   INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS scores (
    url_hash      TEXT NOT NULL,
    scorer        TEXT NOT NULL,
    sentence_idx  INTEGER DEFAULT -1,   -- -1 = document-level aggregate
    score         REAL NOT NULL,        -- [0,1], 1 = hawkish
    rationale     TEXT,
    created_at    TEXT,
    PRIMARY KEY (url_hash, scorer, sentence_idx),
    FOREIGN KEY (url_hash) REFERENCES utterances(url_hash)
);

CREATE TABLE IF NOT EXISTS members (
    speaker        TEXT PRIMARY KEY,
    role           TEXT,
    appointed      TEXT,
    baseline_score REAL,
    prior_summary  TEXT
);

CREATE INDEX IF NOT EXISTS idx_utt_speaker ON utterances(speaker);
CREATE INDEX IF NOT EXISTS idx_utt_date ON utterances(date);
CREATE INDEX IF NOT EXISTS idx_scores_scorer ON scores(scorer);
"""


@contextmanager
def connect(path: str | Path | None = None):
    """Yield a sqlite3 connection with Row factory and FK enforcement."""
    p = Path(path) if path is not None else db_path()
    conn = sqlite3.connect(p)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(path: str | Path | None = None) -> None:
    """Create all tables (idempotent)."""
    with connect(path) as conn:
        conn.executescript(SCHEMA)


def upsert_utterance(conn: sqlite3.Connection, utt: Utterance) -> bool:
    """Insert or replace an utterance. Returns True if it was new."""
    row = utt.to_row()
    existing = conn.execute(
        "SELECT 1 FROM utterances WHERE url_hash = ?", (row["url_hash"],)
    ).fetchone()
    conn.execute(
        """
        INSERT INTO utterances
            (url_hash, url, speaker, role, is_voting, date, source_type,
             venue, is_prepared, text, retrieved_at, in_blackout)
        VALUES
            (:url_hash, :url, :speaker, :role, :is_voting, :date, :source_type,
             :venue, :is_prepared, :text, :retrieved_at, :in_blackout)
        ON CONFLICT(url_hash) DO UPDATE SET
            speaker=excluded.speaker, role=excluded.role,
            is_voting=excluded.is_voting, date=excluded.date,
            source_type=excluded.source_type, venue=excluded.venue,
            is_prepared=excluded.is_prepared, text=excluded.text,
            retrieved_at=excluded.retrieved_at, in_blackout=excluded.in_blackout
        """,
        row,
    )
    return existing is None


def upsert_utterances(conn: sqlite3.Connection, utts: Iterable[Utterance]) -> int:
    """Upsert many; return count of newly-inserted rows."""
    new = 0
    for u in utts:
        if upsert_utterance(conn, u):
            new += 1
    return new


def has_url(conn: sqlite3.Connection, url: str) -> bool:
    """Idempotency check by url (uses url_hash)."""
    from .normalize.schema import Utterance as _U

    h = _U(speaker="", date="", text="", url=url).url_hash
    return (
        conn.execute("SELECT 1 FROM utterances WHERE url_hash = ?", (h,)).fetchone()
        is not None
    )


def upsert_score(
    conn: sqlite3.Connection,
    url_hash: str,
    scorer: str,
    score: float,
    sentence_idx: int = -1,
    rationale: str | None = None,
    created_at: str | None = None,
) -> None:
    conn.execute(
        """
        INSERT INTO scores (url_hash, scorer, sentence_idx, score, rationale, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(url_hash, scorer, sentence_idx) DO UPDATE SET
            score=excluded.score, rationale=excluded.rationale,
            created_at=excluded.created_at
        """,
        (url_hash, scorer, sentence_idx, score, rationale, created_at),
    )


def upsert_member(conn: sqlite3.Connection, row: dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT INTO members (speaker, role, appointed, baseline_score, prior_summary)
        VALUES (:speaker, :role, :appointed, :baseline_score, :prior_summary)
        ON CONFLICT(speaker) DO UPDATE SET
            role=excluded.role, appointed=excluded.appointed,
            baseline_score=excluded.baseline_score,
            prior_summary=excluded.prior_summary
        """,
        {
            "speaker": row["speaker"],
            "role": row.get("role"),
            "appointed": row.get("appointed"),
            "baseline_score": row.get("baseline_score"),
            "prior_summary": row.get("prior_summary"),
        },
    )


def fetch_utterances(
    conn: sqlite3.Connection, speaker: str | None = None
) -> list[dict[str, Any]]:
    if speaker is None:
        cur = conn.execute("SELECT * FROM utterances ORDER BY date")
    else:
        cur = conn.execute(
            "SELECT * FROM utterances WHERE speaker = ? ORDER BY date", (speaker,)
        )
    return [dict(r) for r in cur.fetchall()]
