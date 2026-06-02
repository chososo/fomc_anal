"""Core data objects: Utterance and MemberProfile.

These are plain dataclasses (no IO). `url` is the natural unique key for an
Utterance and is used for idempotent dedup throughout the pipeline.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

# Allowed enumerations (kept loose; validation is advisory, not enforced)
SOURCE_TYPES = {"speech", "testimony", "interview", "minutes", "statement", "press"}
ROLES = {"chair", "vice_chair", "governor", "president", "other"}


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class Utterance:
    """One atomic public statement event with provenance."""

    speaker: str
    date: str  # ISO date 'YYYY-MM-DD'
    text: str
    url: str  # natural unique key
    role: str = "other"
    is_voting: bool = False
    source_type: str = "speech"
    venue: str | None = None
    is_prepared: bool = True
    retrieved_at: str = field(default_factory=_utcnow_iso)
    in_blackout: bool = False

    @property
    def url_hash(self) -> str:
        """Stable hash of the url — used for idempotent skip/dedup."""
        return hashlib.sha256(self.url.encode("utf-8")).hexdigest()

    def to_row(self) -> dict[str, Any]:
        """Flatten to a DB-friendly dict (bools -> int, plus url_hash)."""
        row = asdict(self)
        row["is_voting"] = int(self.is_voting)
        row["is_prepared"] = int(self.is_prepared)
        row["in_blackout"] = int(self.in_blackout)
        row["url_hash"] = self.url_hash
        return row

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "Utterance":
        kept = {f for f in cls.__dataclass_fields__}  # noqa: F841 (clarity)
        return cls(
            speaker=row["speaker"],
            date=row["date"],
            text=row["text"],
            url=row["url"],
            role=row.get("role", "other"),
            is_voting=bool(row.get("is_voting", 0)),
            source_type=row.get("source_type", "speech"),
            venue=row.get("venue"),
            is_prepared=bool(row.get("is_prepared", 1)),
            retrieved_at=row.get("retrieved_at", _utcnow_iso()),
            in_blackout=bool(row.get("in_blackout", 0)),
        )


@dataclass(slots=True)
class MemberProfile:
    """Per-member rollup.

    `score_history` is a list of (date, score) tuples sorted by date.
    `prior_summary` holds a qualitative pre-appointment summary — metadata
    only; it is never numerically compared (see DESIGN.md §2).
    """

    speaker: str
    role: str = "other"
    appointed: str | None = None  # ISO date
    score_history: list[tuple[str, float]] = field(default_factory=list)
    baseline_score: float | None = None
    prior_summary: str | None = None

    def to_row(self) -> dict[str, Any]:
        return {
            "speaker": self.speaker,
            "role": self.role,
            "appointed": self.appointed,
            "baseline_score": self.baseline_score,
            "prior_summary": self.prior_summary,
        }
