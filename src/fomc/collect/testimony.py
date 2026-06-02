"""Congressional testimony collector (stub).

Testimony (e.g. Humphrey-Hawkins) is part of the planned source set but is not
scheduled in the MVP task list. The crawl pattern mirrors ``fed_speeches``:
listing -> roster filter -> body -> Utterance(source_type="testimony").

Left intentionally minimal; flesh out when prioritized. Network code, when
added, must reuse ``collect.http`` (rate limit / robots / retry) and remain
idempotent via url_hash dedup.
"""
from __future__ import annotations


def crawl(*args, **kwargs):  # pragma: no cover - not implemented in MVP
    raise NotImplementedError("testimony.crawl is not part of the MVP scope")
