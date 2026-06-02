"""T1.8 DoD: clear hawkish/dovish examples score in the right direction."""
from __future__ import annotations

from fomc.score import dictionary as d

HAWKISH = [
    "Inflation is too high and we must keep policy restrictive.",
    "The Committee should hike rates further to combat inflation.",
    "Upside risks to inflation mean we have more work to do.",
]
DOVISH = [
    "With disinflation underway, we can be patient and consider a rate cut.",
    "Downside risks and rising unemployment argue for easing soon.",
    "The labor market is cooling, so a more accommodative stance is warranted.",
]


def test_hawkish_examples_above_half():
    for s in HAWKISH:
        assert d.score_sentence(s) > 0.5, s


def test_dovish_examples_below_half():
    for s in DOVISH:
        assert d.score_sentence(s) < 0.5, s


def test_neutral_no_signal():
    assert d.score_sentence("The weather in the region was pleasant.") == 0.5


def test_score_text_aggregate_direction():
    hawk_doc = " ".join(HAWKISH)
    dove_doc = " ".join(DOVISH)
    assert d.score_text(hawk_doc) > 0.5
    assert d.score_text(dove_doc) < 0.5


def test_score_in_range():
    for s in HAWKISH + DOVISH:
        v = d.score_sentence(s)
        assert 0.0 <= v <= 1.0
