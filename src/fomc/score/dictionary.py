"""Dictionary (lexicon) scorer — the baseline.

Score in [0,1] where 1 = hawkish, 0 = dovish, 0.5 = neutral / no signal.
Computed from the (smoothed) difference of hawkish vs dovish term hits, a la
the Loughran-McDonald style word-counting plus a hand-built hawk/dove list.

Pure functions; no IO. ``score_text`` aggregates over sentences.
"""
from __future__ import annotations

import re

from ..normalize.clean import clean_and_segment

# Hand-built hawk/dove lexicon (lowercase). Multi-word phrases supported.
HAWK_TERMS = {
    "tighten", "tightening", "restrictive", "raise rates", "rate hike", "hike",
    "higher for longer", "overheating", "hawkish", "vigilant", "vigilance",
    "elevated inflation", "persistent inflation", "upside risk", "upside risks",
    "combat inflation", "fight inflation", "price stability", "too high",
    "firm", "firmer", "above target", "tight labor", "wage pressure",
    "sticky inflation", "broad-based inflation", "further tightening",
    "keep policy restrictive", "more work to do", "not done",
}
DOVE_TERMS = {
    "accommodative", "accommodation", "ease", "easing", "rate cut", "cut rates",
    "lower rates", "dovish", "stimulus", "stimulate", "downside risk",
    "downside risks", "patient", "patience", "gradual", "cooling", "soften",
    "softening", "slack", "rising unemployment", "labor market weakening",
    "below target", "disinflation", "moderating", "loosen", "support growth",
    "weak demand", "recession risk", "pause", "data dependent",
}


def _count_terms(text: str, terms: set[str]) -> int:
    low = text.lower()
    total = 0
    for term in terms:
        if " " in term or "-" in term:
            total += low.count(term)
        else:
            total += len(re.findall(rf"\b{re.escape(term)}\b", low))
    return total


def score_sentence(sentence: str) -> float:
    """Return hawk-dove score in [0,1] for a single sentence."""
    h = _count_terms(sentence, HAWK_TERMS)
    d = _count_terms(sentence, DOVE_TERMS)
    if h + d == 0:
        return 0.5
    raw = (h - d) / (h + d)  # in [-1, 1]
    return (raw + 1.0) / 2.0  # -> [0, 1]


def score_sentences(sentences: list[str]) -> list[float]:
    return [score_sentence(s) for s in sentences]


def score_text(text: str, presegmented: bool = False) -> float:
    """Aggregate score for a document.

    Sentences with no lexicon hits (0.5) are excluded from the mean so that
    long boilerplate doesn't drag everything to neutral; if nothing has
    signal, returns 0.5.
    """
    sentences = text.split("\n") if presegmented else clean_and_segment(text)
    scored = [(s, score_sentence(s)) for s in sentences]
    signalful = [
        sc for s, sc in scored
        if _count_terms(s, HAWK_TERMS) + _count_terms(s, DOVE_TERMS) > 0
    ]
    if not signalful:
        return 0.5
    return sum(signalful) / len(signalful)


NAME = "dictionary"
