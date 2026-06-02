# fomc-tone-delta

Per-member FOMC tone-delta monitoring & research pipeline.

The goal is **not** alpha discovery — it is a full cycle that runs:
**collect → score → delta → validate → notify**, tracking each FOMC
member's tone change (delta) over time.

> See `DESIGN.md` for rationale, `TASKS.md` for the work plan, and
> `PREREGISTRATION.md` for the (pre-committed) hypotheses.

## Quickstart

```bash
# 1. install (editable)
pip install -e ".[dev]"      # or: uv pip install -e ".[dev]"

# 2. configure secrets
cp .env.example .env         # fill in OPENAI_API_KEY / FRED_API_KEY / KAKAO_TOKEN

# 3. run tests
pytest

# 4. run the pipeline (selects scorer via config)
python -m fomc.run --scorer dictionary
```

## Hard constraints

- `data/raw/` is **immutable** — never overwrite or edit originals.
- Secrets live only in `.env` (gitignored). Only `.env.example` is committed.
- Scrapers are **idempotent** (URL-hash dedup) and respect robots.txt,
  rate limits (>=1s between requests), and set an explicit User-Agent.
  **Crawling is run by the user locally**, not in CI.
- No local LLM, no LangGraph. MVP is a linear pipeline.
- `holdout` (2023–2025) stays sealed until W4.

## Layout

```
src/fomc/
  db.py                       # SQLite tables + upsert
  collect/   fed_speeches, testimony, macro, fraser
  normalize/ schema, clean, segment
  score/     dictionary, judge
  analyze/   profile, delta
  evaluate/  split, nlp_valid, econ_valid, multiple_comp
  notify/    kakao
  run.py                      # orchestrator entrypoint
```

## Results

Filled in at T4.3 — reports the full result set including **null results**
(no cherry-picking).
