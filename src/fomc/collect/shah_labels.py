"""Loader for the Shah et al. (2023) FOMC hawkish-dovish benchmark.

HuggingFace dataset: ``gtfintechlab/fomc_communication`` (3-way labels).
Label convention is normalized here to strings: dovish / hawkish / neutral.

``normalize_labels`` is pure and unit-tested; ``load_shah_labels`` performs the
network download and is run by the user.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import processed_dir

log = logging.getLogger(__name__)

HF_DATASET = "gtfintechlab/fomc_communication"

# Shah et al. integer label -> canonical string
LABEL_MAP = {0: "dovish", 1: "hawkish", 2: "neutral"}
CANONICAL = ("dovish", "hawkish", "neutral")


def _canon_label(value: Any) -> str:
    if isinstance(value, (int,)) or (isinstance(value, str) and value.isdigit()):
        return LABEL_MAP.get(int(value), "neutral")
    v = str(value).strip().lower()
    return v if v in CANONICAL else "neutral"


def normalize_labels(records: Iterable[dict[str, Any]]) -> pd.DataFrame:
    """Normalize raw HF records to a tidy frame: [text, label].

    Accepts records with a 'sentence' or 'text' field and a 'label' field.
    """
    rows = []
    for r in records:
        text = r.get("sentence", r.get("text", ""))
        label = _canon_label(r.get("label"))
        if text:
            rows.append({"text": text, "label": label})
    return pd.DataFrame(rows, columns=["text", "label"])


def label_distribution(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame["label"].value_counts().to_dict()
    dist = {k: int(counts.get(k, 0)) for k in CANONICAL}
    log.info("Shah label distribution: %s (total=%d)", dist, len(frame))
    return dist


def load_shah_labels(
    out_path: str | Path | None = None,
    split: str = "train",
    dataset=None,
) -> Path:  # pragma: no cover - network IO, user-run
    """Download Shah labels from HuggingFace, write parquet, return path."""
    if dataset is None:
        from datasets import load_dataset

        dataset = load_dataset(HF_DATASET, "split", trust_remote_code=True)
    records = list(dataset[split]) if split in dataset else list(dataset)
    frame = normalize_labels(records)
    dist = label_distribution(frame)
    print(f"Shah label distribution: {dist} (total={len(frame)})")

    out = Path(out_path) if out_path else processed_dir() / "labels.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out)
    log.info("wrote %s (%d rows)", out, len(frame))
    return out
