"""FRASER (St. Louis Fed historical archive) collector (stub).

FRASER hosts historical FOMC materials. Not in MVP scope; included to match
the declared repo structure. When implemented, reuse ``collect.http`` and the
idempotent upsert path, and respect FRASER's terms / rate limits.
"""
from __future__ import annotations


def crawl(*args, **kwargs):  # pragma: no cover - not implemented in MVP
    raise NotImplementedError("fraser.crawl is not part of the MVP scope")
