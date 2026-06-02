"""T3.2 DoD: dictionary vs (fake) GPT-judge accuracy/F1 table."""
from __future__ import annotations

import pandas as pd

from fomc.evaluate import nlp_valid as nv
from fomc.score import dictionary


def test_metrics_basic():
    gold = ["hawkish", "dovish", "neutral", "hawkish"]
    pred = ["hawkish", "dovish", "neutral", "dovish"]
    assert nv.accuracy(gold, pred) == 0.75
    assert 0.0 <= nv.macro_f1(gold, pred) <= 1.0


def test_score_to_label():
    assert nv.score_to_label(0.9) == "hawkish"
    assert nv.score_to_label(0.1) == "dovish"
    assert nv.score_to_label(0.5) == "neutral"


def _labels_df():
    return pd.DataFrame({
        "text": [
            "We must hike rates further to fight inflation.",
            "Keep policy restrictive; inflation too high.",
            "We can be patient and consider a rate cut.",
            "Easing is warranted as unemployment rises.",
        ],
        "label": ["hawkish", "hawkish", "dovish", "dovish"],
    })


def test_compare_scorers_table():
    df = _labels_df()

    # perfect oracle judge keyed off gold for table-shape testing
    gold_map = dict(zip(df["text"], df["label"], strict=True))
    def oracle(t):
        return 0.9 if gold_map[t] == "hawkish" else 0.1

    table = nv.compare_scorers(
        df,
        {"dictionary": dictionary.score_sentence, "gpt-judge": oracle},
    )
    assert set(table["scorer"]) == {"dictionary", "gpt-judge"}
    assert {"accuracy", "macro_f1", "n"}.issubset(table.columns)
    # dictionary should classify these clear examples well
    dict_acc = table.loc[table.scorer == "dictionary", "accuracy"].iloc[0]
    assert dict_acc >= 0.75
    # oracle is perfect
    assert table.loc[table.scorer == "gpt-judge", "accuracy"].iloc[0] == 1.0
