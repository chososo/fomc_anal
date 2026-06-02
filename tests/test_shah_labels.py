"""T1.5 DoD: label normalization + distribution counts."""
from __future__ import annotations

from fomc.collect import shah_labels


def test_normalize_int_labels():
    recs = [
        {"sentence": "Rates may need to rise further.", "label": 1},
        {"sentence": "We see scope for easing.", "label": 0},
        {"sentence": "Data were mixed.", "label": 2},
        {"sentence": "", "label": 1},  # dropped (empty text)
    ]
    df = shah_labels.normalize_labels(recs)
    assert list(df.columns) == ["text", "label"]
    assert len(df) == 3
    assert set(df["label"]) == {"hawkish", "dovish", "neutral"}


def test_normalize_string_labels():
    recs = [
        {"text": "a", "label": "Hawkish"},
        {"text": "b", "label": "dovish"},
        {"text": "c", "label": "weird"},  # -> neutral fallback
    ]
    df = shah_labels.normalize_labels(recs)
    assert df.loc[df.text == "a", "label"].iloc[0] == "hawkish"
    assert df.loc[df.text == "c", "label"].iloc[0] == "neutral"


def test_distribution_keys():
    recs = [{"text": f"s{i}", "label": 1} for i in range(5)] + [
        {"text": f"d{i}", "label": 0} for i in range(2)
    ]
    df = shah_labels.normalize_labels(recs)
    dist = shah_labels.label_distribution(df)
    assert dist == {"dovish": 2, "hawkish": 5, "neutral": 0}
