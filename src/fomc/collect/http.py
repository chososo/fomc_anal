"""Polite HTTP helper for scrapers.

Implements the etiquette required by TASKS.md §1:
- explicit User-Agent
- >=1s between requests (rate limit)
- robots.txt check
- retry with backoff + timeout
- simple on-disk cache (idempotency / avoid re-fetching)

Pure-ish: the actual ``requests`` import is lazy so importing this module
never requires network libs to be installed for unit tests.
"""
from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

from ..config import MIN_REQUEST_INTERVAL_SEC, USER_AGENT

log = logging.getLogger(__name__)

_LAST_REQUEST_AT = 0.0


def _cache_dir() -> Path:
    d = Path(".cache/http")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cache_path(url: str) -> Path:
    h = hashlib.sha256(url.encode("utf-8")).hexdigest()
    return _cache_dir() / f"{h}.html"


def _rate_limit() -> None:
    global _LAST_REQUEST_AT
    elapsed = time.monotonic() - _LAST_REQUEST_AT
    if elapsed < MIN_REQUEST_INTERVAL_SEC:
        time.sleep(MIN_REQUEST_INTERVAL_SEC - elapsed)
    _LAST_REQUEST_AT = time.monotonic()


def can_fetch(url: str, user_agent: str = USER_AGENT) -> bool:
    """Check robots.txt for the host of ``url``."""
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    rp = RobotFileParser()
    rp.set_url(robots_url)
    try:
        rp.read()
    except Exception as e:  # pragma: no cover - network
        log.warning("could not read robots.txt (%s): %s; refusing", robots_url, e)
        return False
    return rp.can_fetch(user_agent, url)


def fetch(
    url: str,
    *,
    use_cache: bool = True,
    timeout: float = 20.0,
    retries: int = 3,
    check_robots: bool = True,
) -> str:  # pragma: no cover - network IO, user-run
    """Fetch ``url`` politely, returning the response text.

    Uses cache when available; respects robots.txt and rate limits.
    """
    cache = _cache_path(url)
    if use_cache and cache.exists():
        log.info("cache hit %s", url)
        return cache.read_text(encoding="utf-8")

    if check_robots and not can_fetch(url):
        raise PermissionError(f"robots.txt disallows fetching {url}")

    import requests  # lazy

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        _rate_limit()
        try:
            resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
            resp.raise_for_status()
            if use_cache:
                cache.write_text(resp.text, encoding="utf-8")
            return resp.text
        except Exception as e:
            last_err = e
            wait = 2 ** attempt
            log.warning("fetch failed (%d/%d) %s: %s; retry in %ds", attempt, retries, url, e, wait)
            time.sleep(wait)
    raise RuntimeError(f"failed to fetch {url}: {last_err}")
