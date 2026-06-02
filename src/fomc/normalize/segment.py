"""Sentence segmentation.

Default splitter is a dependency-free regex (works offline, deterministic).
If ``nltk`` punkt is available it is used; otherwise we fall back to the regex.
"""
from __future__ import annotations

import re

# Abbreviations whose trailing period must NOT end a sentence.
_ABBREVS = (
    "Mr.", "Mrs.", "Ms.", "Dr.", "Gov.", "Sen.", "Rep.", "St.", "vs.",
    "etc.", "Inc.", "Co.", "U.S.", "e.g.", "i.e.", "No.", "Fig.", "Jr.", "Sr.",
)
_DOT = "\x00"  # placeholder for protected periods

# Fixed-width lookbehind: split after . ! ? when followed by space + opener.
_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[\"“'(A-Z0-9])")


def _regex_split(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    # Protect decimals (2.5) and known abbreviations from being split points.
    text = re.sub(r"(\d)\.(\d)", rf"\1{_DOT}\2", text)
    for ab in _ABBREVS:
        text = text.replace(ab, ab.replace(".", _DOT))
    parts = _SPLIT_RE.split(text)
    return [p.replace(_DOT, ".").strip() for p in parts if p.strip()]


def split_sentences(text: str, use_nltk: bool = True) -> list[str]:
    """Return a list of sentences."""
    if use_nltk:
        try:  # pragma: no cover - depends on optional data
            import nltk

            return [s.strip() for s in nltk.sent_tokenize(text) if s.strip()]
        except Exception:
            pass
    return _regex_split(text)
