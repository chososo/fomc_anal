"""T1.7 DoD: cleaning leaves only policy-relevant sentences (snapshot)."""
from __future__ import annotations

from fomc.normalize import clean, segment

SAMPLE = (
    "Good afternoon. Thank you for the kind introduction. "
    "The views I express here are my own and do not necessarily reflect those of the Committee. "
    "Inflation remains too high and the Committee is strongly committed to returning it to 2 percent. "
    "I believe we should keep policy restrictive until we are confident inflation is moving lower. "
    "In closing, let me thank the organizers again."
)


def test_split_sentences_offline():
    sents = segment.split_sentences(SAMPLE, use_nltk=False)
    assert len(sents) == 6
    assert sents[0] == "Good afternoon."


def test_clean_keeps_only_policy():
    out = clean.clean_and_segment(SAMPLE, use_nltk=False)
    # snapshot: exactly the two policy sentences survive
    assert out == [
        "Inflation remains too high and the Committee is strongly committed to "
        "returning it to 2 percent.",
        "I believe we should keep policy restrictive until we are confident "
        "inflation is moving lower.",
    ]


def test_is_boilerplate():
    assert clean.is_boilerplate("Good morning, everyone.")
    assert clean.is_boilerplate("Thank you all.")
    assert not clean.is_boilerplate(
        "We will keep rates restrictive to bring inflation down."
    )
