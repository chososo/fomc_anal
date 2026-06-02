"""T4.1 holdout driver — opens the seal exactly once and runs validation.

This is the *only* place that legitimately reads holdout (2023-2025) data. It
records a marker file so an accidental second run is refused (the holdout must
be evaluated once). Pass ``force=True`` only with a very good reason.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from . import econ_valid, nlp_valid, split

log = logging.getLogger(__name__)

DEFAULT_MARKER = Path(".holdout_opened")


def _check_marker(marker: Path, force: bool) -> None:
    if marker.exists() and not force:
        raise RuntimeError(
            f"holdout already opened (marker {marker}); refusing to re-run. "
            "Use force=True only with explicit justification."
        )


def run_holdout_evaluation(
    scores: pd.DataFrame,
    macro: pd.DataFrame | None = None,
    labels_scored: pd.DataFrame | None = None,
    *,
    score_col: str = "score",
    date_col: str = "date",
    marker: Path | None = None,
    force: bool = False,
) -> dict[str, pd.DataFrame]:
    """Open the seal and evaluate on the holdout window once.

    Parameters
    ----------
    scores : (date, score[, ...]) frame across all dates.
    macro  : macro frame for econ validity (optional).
    labels_scored : frame with text/label/score for NLP validity (optional).

    Returns a dict of result tables. Writes a marker on success.
    """
    marker = marker or DEFAULT_MARKER
    _check_marker(marker, force)

    split.unlock_holdout()
    results: dict[str, pd.DataFrame] = {}

    holdout_scores = split.get_split(scores, "holdout", date_col=date_col)
    results["holdout_scores"] = holdout_scores

    if macro is not None and not holdout_scores.empty:
        econ = econ_valid.run_econ_validity(holdout_scores, macro, score_col=score_col)
        results["correlations"] = econ["correlations"]
        results["regressions"] = econ["regressions"]

    if labels_scored is not None and date_col in labels_scored.columns:
        ho_labels = split.get_split(labels_scored, "holdout", date_col=date_col)
        if not ho_labels.empty:
            score_map = dict(zip(ho_labels["text"], ho_labels[score_col], strict=True))
            res = nlp_valid.compare_scorers(
                ho_labels, {"_precomputed": lambda t: score_map[t]}
            )
            results["nlp"] = res

    marker.write_text("opened\n")
    log.warning("holdout evaluation complete; marker written to %s", marker)
    return results
