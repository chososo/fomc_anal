"""Pipeline orchestrator: collect -> clean -> segment -> score -> delta.

Entry point (``python -m fomc.run``). Scorer is selectable via ``--scorer``.
Crawling itself is user-run; this orchestrator scores whatever utterances are
already in the DB (optionally ingesting saved HTML fixtures for a dry run) and
writes a per-member delta table to ``data/processed/member_deltas.parquet``.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from . import db
from .analyze import delta as delta_mod
from .analyze import profile as profile_mod
from .collect import roster
from .config import processed_dir
from .normalize.clean import clean_and_segment
from .score import dictionary as dict_scorer

log = logging.getLogger(__name__)


def _make_scorer(name: str, client=None):
    """Return an object exposing .name and a callable producing a [0,1] score."""
    if name == dict_scorer.NAME:
        class _Dict:
            name = dict_scorer.NAME

            def score(self, text: str):
                return {"score": dict_scorer.score_text(text), "rationale": ""}

        return _Dict()
    from .score import judge

    if name == judge.GPT_JUDGE:
        return judge.GPTJudge(client=client)
    if name == judge.LOGIT_JUDGE:
        return judge.LogitJudge(client=client)
    raise ValueError(f"unknown scorer: {name}")


def score_all(conn, scorer) -> int:
    """Score every utterance (document level) with ``scorer``; store results."""
    from datetime import UTC, datetime

    rows = db.fetch_utterances(conn)
    n = 0
    for r in rows:
        sentences = clean_and_segment(r["text"])
        text = "\n".join(sentences) if sentences else r["text"]
        # dictionary already segments internally; pass cleaned doc for judges.
        if scorer.name == dict_scorer.NAME:
            score = dict_scorer.score_text(r["text"])
            rationale = ""
        else:
            out = scorer.score(text)
            score, rationale = out["score"], out.get("rationale", "")
        db.upsert_score(
            conn, r["url_hash"], scorer.name, score,
            rationale=rationale, created_at=datetime.now(UTC).isoformat(),
        )
        n += 1
    return n


def build_delta_table(conn, scorer_name: str, baseline_months: int = 6) -> pd.DataFrame:
    """Per-member latest deltas as a DataFrame."""
    speakers = [r["speaker"] for r in conn.execute(
        "SELECT DISTINCT speaker FROM utterances ORDER BY speaker"
    ).fetchall()]

    records = []
    for sp in speakers:
        pts = profile_mod.load_member_points(conn, sp, scorer_name)
        if not pts:
            continue
        entry = roster.match(sp)
        prof = profile_mod.build_profile(
            sp, pts,
            role=entry.role if entry else "other",
            appointed=None,
            baseline_months=baseline_months,
        )
        summary = delta_mod.latest_deltas(prof.score_history, prof.baseline_score)
        records.append({
            "speaker": sp,
            "role": prof.role,
            "n_obs": len(pts),
            "baseline_score": prof.baseline_score,
            **summary,
        })
    return pd.DataFrame.from_records(records)


def run_pipeline(
    db_path: str | Path | None = None,
    scorer_name: str = dict_scorer.NAME,
    client=None,
    out_path: str | Path | None = None,
) -> Path:
    db.init_db(db_path)
    scorer = _make_scorer(scorer_name, client=client)
    with db.connect(db_path) as conn:
        n = score_all(conn, scorer)
        log.info("scored %d utterances with %s", n, scorer_name)
        table = build_delta_table(conn, scorer_name)

    out = Path(out_path) if out_path else processed_dir() / "member_deltas.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out)
    log.info("wrote %s (%d members)", out, len(table))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="FOMC tone-delta pipeline")
    p.add_argument("--scorer", default=dict_scorer.NAME,
                   choices=[dict_scorer.NAME, "gpt-judge", "logit-judge"])
    p.add_argument("--db", default=None, help="SQLite path (default: fomc.db)")
    p.add_argument("--out", default=None, help="output parquet path")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    out = run_pipeline(db_path=args.db, scorer_name=args.scorer, out_path=args.out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
