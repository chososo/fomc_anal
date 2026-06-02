# CLAUDE.md — working notes for AI agents on this repo

This file orients an agent (or human) working in `fomc-tone-delta`.

## What this is
A monitoring/research pipeline that groups FOMC members' public statements
per member and tracks tone change (delta) over time. Cycle:
collect → score → delta → validate → notify. Process matters more than alpha.

## Non-negotiables (see TASKS.md §1)
- `data/raw/` is immutable. Read it; never write it.
- Secrets only via `.env` (gitignored). Commit `.env.example` only.
- Scrapers are idempotent (URL-hash dedup) and polite (robots.txt,
  >=1s rate limit, explicit User-Agent). Crawling is **run by the user**,
  not in CI. Code paths must support a network-free `dry_run`.
- No local LLM. No LangGraph. Linear pipeline.
- `holdout` (2023–2025) is sealed until T4.1.

## Conventions (see TASKS.md §5)
- Small modules, pure functions; push IO/side-effects to the edges.
- Every external call: cache + retry + timeout.
- Every task ships >=1 test. Seed all randomness.
- Commit per task ID, e.g. `T1.2: schema + sqlite init`.
- Show structure before generating large files.

## Stack
Python 3.11+, SQLite (`fomc.db`) + Parquet (`data/processed/`),
dictionary + GPT-judge + logit-judge scorers, `fredapi` macro,
HuggingFace Shah et al. 2023 hawkish-dovish labels, pytest + ruff.

## Where things live
- `src/fomc/normalize/schema.py` — `Utterance`, `MemberProfile` dataclasses.
- `src/fomc/db.py` — SQLite schema + upsert (url is unique key).
- `src/fomc/score/` — scorers; each tags rows with its scorer name.
- `src/fomc/analyze/` — per-member profile + delta math.
- `src/fomc/evaluate/` — time split, NLP/econ validity, multiple-comparison.
- `src/fomc/run.py` — orchestrator entrypoint.

## Testing
`pytest`. Tests must not hit the network or the live OpenAI API; use
fixtures in `tests/fixtures/` and monkeypatched clients.
