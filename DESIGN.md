# DESIGN.md — rationale

This captures the *why* behind the pipeline. `TASKS.md` is the executable
work list; this is the reasoning it leans on.

## 1. Problem framing
FOMC policy is made by a committee of individuals whose views drift. Most
tone analysis aggregates to the **meeting** level (statement/minutes), which
washes out who is moving and how fast. We instead group utterances **per
member** and track each member's tone *delta* — change relative to their own
recent baseline and relative to their tone at appointment. The deliverable is
a working monitoring loop, not a trading signal.

## 2. Core objects
- **Utterance** — one atomic public statement event with provenance.
  Fields: `speaker, role, is_voting, date, source_type, venue,
  is_prepared, text, url, retrieved_at, in_blackout`.
  `url` is the natural unique key (idempotency / dedup).
- **MemberProfile** — per-member rollup: `score_history` (time series),
  `baseline_score` (mean of first N months after appointment), and a
  qualitative *prior* slot (pre-appointment writings summary — metadata
  only, never numerically compared).

## 3. Scoring (MVP)
Three scorers, each writing to `scores` tagged with its name so they can be
compared head-to-head:
1. **dictionary** (baseline) — hawk/dove lexicon (Loughran-McDonald +
   hawk-dove word list); score in [0,1], 1 = hawkish.
2. **GPT-judge** (main) — OpenAI structured JSON output (score + rationale).
3. **logit-judge** — continuous score from logprobs of "Hawkish"/"Dovish".

**DCS** (dual-axis consistency requiring hidden states) is excluded from MVP
— it needs a local model we don't have. If buffer remains, an embedding-based
**DCS-lite** is a separate task (T4.4) using `text-embedding-3-large`.

All score conventions: **higher = more hawkish**, range [0,1], 0.5 = neutral.

## 4. Delta logic
From a member's `score_history`:
- `delta_vs_self` — current vs rolling baseline (own recent mean).
- `delta_vs_origin` — current vs appointment-era baseline.
- `velocity` — trend/slope of the delta (how fast they're moving).

## 5. Validation (sealed-holdout discipline)
Time split: **train ≤2019 / val 2020–22 / holdout 2023–25**. No look-ahead:
a score at time *t* may use only information available at *t*. Holdout is
opened exactly once (T4.1).
- **NLP validity** — scorer vs Shah et al. labels (accuracy/F1).
- **Econ validity** — scores vs CPI/PPI YoY (Pearson/Spearman) and rate
  regressions `y = α + β·s̃ + ε` with Newey-West (HAC) standard errors,
  across 2/10/20-year tenors.
- **Multiple comparisons** — Benjamini-Hochberg FDR over a pre-registered
  family size; benchmark gate (member delta vs absolute score vs dictionary
  vs meeting-level aggregate delta).

## 6. Notify
KakaoTalk "send to me" REST: push new utterance + delta summary.

## 7. Explicitly out of scope (now)
Local LLMs, LangGraph, crawling all 12 regional Feds, topic decomposition,
multi-agent simulation (Phase 2). Raw-data mutation and early holdout access
are forbidden.
