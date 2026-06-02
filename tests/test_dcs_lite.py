"""T4.4 DoD: calibration converges; NLP validity comparable to a judge."""
from __future__ import annotations

import numpy as np

from fomc.evaluate import nlp_valid
from fomc.score import dcs_lite


def _fake_embed_fn(seed=0):
    """Deterministic 2-D embeddings: hawk words -> ~[1,0], dove -> ~[0,1]."""
    rng = np.random.default_rng(seed)
    hawk_words = ("hawk", "tighter", "higher", "restrictive", "inflation", "hike", "fight")
    dove_words = ("dov", "looser", "lower", "ease", "easier", "employment", "weaken")

    def embed(texts):
        out = []
        for t in texts:
            low = t.lower()
            h = sum(low.count(w) for w in hawk_words)
            d = sum(low.count(w) for w in dove_words)
            base = np.array([h + 0.1, d + 0.1], dtype=float)
            base = base / np.linalg.norm(base)
            base = base + rng.normal(0, 0.01, size=2)
            out.append(base)
        return np.array(out)

    return embed


HAWK = [
    "Inflation is too high; keep policy restrictive and hike rates.",
    "We must fight inflation with tighter and higher rates.",
    "Restrictive policy is needed; inflation pressures persist.",
]
DOVE = [
    "Time to ease; lower rates to support employment.",
    "Looser policy as the labor market weakens.",
    "We can ease toward an easier stance to help employment.",
]


def test_calibration_converges():
    m = dcs_lite.DCSLite(_fake_embed_fn())
    texts = HAWK + DOVE
    labels = ["hawkish"] * 3 + ["dovish"] * 3
    losses = m.calibrate(texts, labels, epochs=400, lr=0.5, seed=1)
    # loss decreases substantially (converges)
    assert losses[-1] < losses[0]
    assert losses[-1] < 0.3


def test_score_direction():
    m = dcs_lite.DCSLite(_fake_embed_fn())
    m.calibrate(HAWK + DOVE, ["hawkish"] * 3 + ["dovish"] * 3, seed=1)
    assert m.score(HAWK[0])["score"] > 0.5
    assert m.score(DOVE[0])["score"] < 0.5


def test_nlp_validity_vs_judge():
    m = dcs_lite.DCSLite(_fake_embed_fn())
    m.calibrate(HAWK + DOVE, ["hawkish"] * 3 + ["dovish"] * 3, seed=1)

    import pandas as pd
    df = pd.DataFrame({"text": HAWK + DOVE, "label": ["hawkish"] * 3 + ["dovish"] * 3})

    # oracle "judge" for comparison
    gold = dict(zip(df.text, df.label, strict=True))
    table = nlp_valid.compare_scorers(df, {
        "dcs-lite": lambda t: m.score(t)["score"],
        "gpt-judge": lambda t: 0.9 if gold[t] == "hawkish" else 0.1,
    })
    dcs_acc = table.loc[table.scorer == "dcs-lite", "accuracy"].iloc[0]
    assert dcs_acc >= 0.8  # comparable to the judge on clean examples


def test_delta_consistency_runs():
    m = dcs_lite.DCSLite(_fake_embed_fn())
    val = m.delta_consistency([DOVE[0], HAWK[0]])
    assert 0.0 <= val <= 1.0
