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
  config.py                   # paths + .env loading
  db.py                       # SQLite tables + upsert (url = unique key)
  collect/   fed_speeches, testimony, macro, fraser, shah_labels, http, roster
  normalize/ schema, clean, segment
  score/     dictionary, judge (gpt-judge + logit-judge), dcs_lite
  analyze/   profile, delta
  evaluate/  split, nlp_valid, econ_valid, multiple_comp, holdout
  notify/    kakao
  run.py                      # orchestrator entrypoint
```

## End-to-end reproduction

The pipeline is split into **user-run data acquisition** (network/API, done
locally) and **deterministic processing/validation** (runs anywhere, no
network — covered by tests).

### 0. Setup
```bash
pip install -e ".[dev]"
cp .env.example .env          # add OPENAI_API_KEY / FRED_API_KEY / KAKAO_TOKEN
pytest -q                     # all green, no network needed
```

### 1. Acquire data (local, network — run by you)
```bash
# Macro (FRED): CPI/PPI YoY + 2/10/20y treasuries -> data/processed/macro.parquet
python -c "from fomc.collect.macro import collect_macro; collect_macro()"

# Gold labels (HuggingFace, Shah et al. 2023) -> data/processed/labels.parquet
python -c "from fomc.collect.shah_labels import load_shah_labels; load_shah_labels()"

# FOMC speeches (federalreserve.gov) -> fomc.db  (polite + idempotent)
python -c "from fomc.collect.fed_speeches import crawl; crawl(limit=50)"
```
Re-running any collector is safe: speeches dedup by url-hash; macro/labels
overwrite their own processed parquet (raw inputs are never mutated).

### 2. Score + delta
```bash
python -m fomc.run --scorer dictionary -v        # baseline
python -m fomc.run --scorer gpt-judge   -v        # main (uses OPENAI_API_KEY)
# -> data/processed/member_deltas.parquet (per-member latest score + deltas)
```
The GPT scorers cache every call in `.judge_cache/`, so re-runs cost nothing.
Pilot runs default to `gpt-4o-mini` (`OPENAI_MODEL` in `.env`).

### 3. Validate (val only — holdout stays sealed)
```python
from fomc.evaluate import nlp_valid, econ_valid, multiple_comp, split
# NLP validity: scorer vs Shah labels (accuracy / macro-F1)
# Econ validity: scores vs CPI/PPI YoY (Pearson/Spearman) + rate regression w/ Newey-West
# Multiple comparisons: BH-FDR over the PREREGISTRATION family size + benchmark gate
```
`split.get_split(df, "holdout")` raises `HoldoutSealedError` — by design.

### 4. Open the holdout — once (T4.1)
```python
from fomc.evaluate.holdout import run_holdout_evaluation
res = run_holdout_evaluation(scores_df, macro_df, labels_scored_df)
```
A `.holdout_opened` marker is written; a second run is refused.

### 5. Notify
```python
from fomc.notify.kakao import send_to_me, format_delta_message
send_to_me(format_delta_message("Christopher Waller", summary), dry_run=True)  # preview
```

## Results

> **Reporting discipline (no cherry-picking).** When the real pipeline is run,
> report the *full* pre-registered family of results — **including null and
> negative results** — in the table below. Do not drop hypotheses, horizons,
> or members after seeing outcomes. Significance must be reported both raw and
> after BH-FDR correction (T3.4), and the benchmark gate (member-delta vs
> absolute score vs dictionary vs meeting-level delta) must be shown pass/fail.

| Hypothesis | Signal | Target | Horizon | n | effect (β / r) | p (raw) | p (BH) | gate |
|------------|--------|--------|---------|---|----------------|---------|--------|------|
| H1 | _tbd_ | | | | | | | |
| H2 | | | | | | | | |
| H3 | | | | | | | | |
| H4 | | | | | | | | |
| H5 | | | | | | | | |

Validation status as of this commit: the pipeline and all metric code are
implemented and unit-tested on synthetic/fixture data. Numeric results are
populated only after the user-run data acquisition steps above; **none have
been fabricated**.

## Implementation status

All tasks T1.1–T4.4 are implemented with passing tests. Network crawling and
live OpenAI/Kakao calls are exercised via injectable clients / dry-run in
tests and are meant to be run by the user locally (see §1).
