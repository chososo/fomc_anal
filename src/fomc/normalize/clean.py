"""Rule-based cleaning: strip greetings, acknowledgements, logistics, and
standard boilerplate so only policy-relevant sentences remain.

Pure functions; no IO. Conservative by design — better to keep a borderline
sentence than to drop policy content.
"""
from __future__ import annotations

import re

from .segment import split_sentences

# Sentences matching any of these (case-insensitive) are dropped.
_BOILERPLATE = [
    r"\bthank you\b",
    r"\bthanks\b",
    r"\bgood (morning|afternoon|evening)\b",
    r"\bit('| i)s (a |my )?(great )?(pleasure|honor|privilege)\b",
    r"\bpleased to be here\b",
    r"\bkind introduction\b",
    r"\bdelighted to\b",
    r"\bi('| a)m (happy|glad|honored) to\b",
    # standard disclaimer
    r"\bviews (i (express|present)|expressed).*(my own|do not necessarily)\b",
    r"\bdo not necessarily reflect those of\b",
    # logistics / housekeeping
    r"\b(slides?|chart|figure|q&a|questions? and answers?)\b.*\b(available|after|following)\b",
    r"\bbefore i (begin|start|conclude)\b",
    r"\blet me (begin|start|close|conclude) by\b",
    r"\bin (closing|conclusion)\b",
    r"\bturn(ing)? to my (colleagues|fellow)\b",
]

_BOILERPLATE_RE = [re.compile(p, re.IGNORECASE) for p in _BOILERPLATE]

# Very short fragments (e.g., section headers) are noise.
_MIN_WORDS = 4


def is_boilerplate(sentence: str) -> bool:
    s = sentence.strip()
    if len(s.split()) < _MIN_WORDS:
        return True
    return any(rx.search(s) for rx in _BOILERPLATE_RE)


def clean_text(text: str) -> str:
    """Normalize whitespace and strip footnote markers."""
    text = re.sub(r"\[\d+\]|\(\d+\)", " ", text)  # footnote refs
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_sentences(sentences: list[str]) -> list[str]:
    """Drop boilerplate/greeting/logistics sentences."""
    return [s for s in sentences if not is_boilerplate(s)]


def clean_and_segment(text: str, use_nltk: bool = True) -> list[str]:
    """Full path: clean -> segment -> filter. Returns policy-relevant sentences."""
    sentences = split_sentences(clean_text(text), use_nltk=use_nltk)
    return clean_sentences(sentences)
