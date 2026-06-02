# PREREGISTRATION.md

> ⚠️ **DO NOT EDIT AFTER FILLING IN.** This file is pre-committed *before*
> looking at validation/holdout results. Editing hypotheses after seeing
> results invalidates the multiple-comparison correction (T3.4) and the
> sealed-holdout discipline (T4.1). If something must change, add a dated
> **amendment** at the bottom — never rewrite the original slots.

- **Author:** _______________
- **Date committed (UTC):** _______________
- **Git commit at time of preregistration:** _______________

---

## Family size (for Benjamini-Hochberg FDR, T3.4)

Total number of hypothesis tests in the family: **____**

> This is the `m` used in BH-FDR. Count every test you will run across H1–H5
> (signals × targets × horizons). Fix it here before any test is run.

FDR level (q): **____** (e.g. 0.10)

---

## Hypotheses

Each hypothesis fixes: **[signal definition / target / direction / horizon]**.

### H1
- **Signal definition:**
- **Target:**
- **Direction (sign of effect):**
- **Horizon:**
- **Test/statistic:**

### H2
- **Signal definition:**
- **Target:**
- **Direction:**
- **Horizon:**
- **Test/statistic:**

### H3
- **Signal definition:**
- **Target:**
- **Direction:**
- **Horizon:**
- **Test/statistic:**

### H4
- **Signal definition:**
- **Target:**
- **Direction:**
- **Horizon:**
- **Test/statistic:**

### H5
- **Signal definition:**
- **Target:**
- **Direction:**
- **Horizon:**
- **Test/statistic:**

---

## Benchmarks (gate, T3.4)
The primary signal (per-member delta) must beat these benchmarks to pass:
- [ ] absolute score (no delta)
- [ ] dictionary scorer
- [ ] meeting-level aggregate delta

---

## Amendments (append-only; dated)
<!-- e.g. 2026-06-15: clarified H2 horizon from 1d to 5d due to data gap. -->
