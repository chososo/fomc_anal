"""NLP validity: compare scorer outputs to Shah et al. gold labels.

Scores in [0,1] are thresholded into dovish/neutral/hawkish and compared with
the gold labels via accuracy and macro-F1. Metrics are implemented here (no
sklearn dependency).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import pandas as pd

LABELS = ("dovish", "neutral", "hawkish")


def score_to_label(score: float, lo: float = 0.45, hi: float = 0.55) -> str:
    if score < lo:
        return "dovish"
    if score > hi:
        return "hawkish"
    return "neutral"


def accuracy(gold: Sequence[str], pred: Sequence[str]) -> float:
    if not gold:
        return 0.0
    correct = sum(1 for g, p in zip(gold, pred, strict=True) if g == p)
    return correct / len(gold)


def _prf(gold: Sequence[str], pred: Sequence[str], cls: str) -> tuple[float, float, float]:
    tp = sum(1 for g, p in zip(gold, pred, strict=True) if p == cls and g == cls)
    fp = sum(1 for g, p in zip(gold, pred, strict=True) if p == cls and g != cls)
    fn = sum(1 for g, p in zip(gold, pred, strict=True) if p != cls and g == cls)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1


def macro_f1(gold: Sequence[str], pred: Sequence[str]) -> float:
    f1s = [_prf(gold, pred, c)[2] for c in LABELS]
    return sum(f1s) / len(f1s)


def evaluate_scorer(
    texts: Sequence[str],
    gold: Sequence[str],
    score_fn: Callable[[str], float],
    lo: float = 0.45,
    hi: float = 0.55,
) -> dict[str, float]:
    pred = [score_to_label(score_fn(t), lo, hi) for t in texts]
    return {
        "accuracy": accuracy(gold, pred),
        "macro_f1": macro_f1(gold, pred),
        "n": float(len(texts)),
    }


def compare_scorers(
    labels_df: pd.DataFrame,
    scorers: dict[str, Callable[[str], float]],
    text_col: str = "text",
    label_col: str = "label",
    lo: float = 0.45,
    hi: float = 0.55,
) -> pd.DataFrame:
    """Return a table: one row per scorer with accuracy/macro_f1/n."""
    texts = labels_df[text_col].tolist()
    gold = labels_df[label_col].tolist()
    rows = []
    for name, fn in scorers.items():
        m = evaluate_scorer(texts, gold, fn, lo, hi)
        rows.append({"scorer": name, **m})
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
