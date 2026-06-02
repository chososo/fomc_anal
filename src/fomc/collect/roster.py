"""FOMC roster: who we collect (board + chair/vice + current voting members).

Per TASKS.md §1/T1.6 we restrict crawling to the Board of Governors plus the
chair/vice-chair and current voting members — NOT all 12 regional Feds.

This is a small, hand-maintained allow-list. ``is_eligible`` matches on a
case-insensitive surname substring so listing pages with "Governor Waller"
or "Christopher J. Waller" both resolve.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RosterEntry:
    name: str
    role: str  # chair | vice_chair | governor | president
    is_voting: bool


# As of ~2024-2025. Update as the committee changes; this drives the filter.
ROSTER: tuple[RosterEntry, ...] = (
    RosterEntry("Jerome Powell", "chair", True),
    RosterEntry("Philip Jefferson", "vice_chair", True),
    RosterEntry("Michael Barr", "governor", True),
    RosterEntry("Michelle Bowman", "governor", True),
    RosterEntry("Lisa Cook", "governor", True),
    RosterEntry("Adriana Kugler", "governor", True),
    RosterEntry("Christopher Waller", "governor", True),
    # NY Fed president is a permanent voter
    RosterEntry("John Williams", "president", True),
)

_BY_SURNAME = {e.name.split()[-1].lower(): e for e in ROSTER}


def match(name: str) -> RosterEntry | None:
    """Return the roster entry whose surname appears in ``name``, else None."""
    low = name.lower()
    for surname, entry in _BY_SURNAME.items():
        if surname in low:
            return entry
    return None


def is_eligible(name: str) -> bool:
    return match(name) is not None
