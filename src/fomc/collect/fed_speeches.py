"""federalreserve.gov speech crawler.

Flow: parse the speech listing -> filter to eligible members (roster) ->
fetch each speech body -> normalize to ``Utterance`` -> upsert to SQLite.

Idempotent: dedup by url (url_hash); re-running skips already-stored speeches.

Parsing functions are pure and tested via saved-HTML fixtures (dry-run). The
live crawl (``crawl``) hits the network and is run by the user locally.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from .. import db
from ..normalize.schema import Utterance
from . import roster

log = logging.getLogger(__name__)

BASE = "https://www.federalreserve.gov"
DEFAULT_LISTING = f"{BASE}/newsevents/speeches.htm"


def parse_listing(html: str, base_url: str = BASE) -> list[dict[str, Any]]:
    """Parse a speech listing page into [{url, date, speaker, title}].

    Robust to minor markup variance: each item is an element carrying a date
    and an anchor to the speech body.
    """
    soup = BeautifulSoup(html, "html.parser")
    items: list[dict[str, Any]] = []

    for row in soup.select("[data-speech], .row.ng-scope, .item, li.speech"):
        a = row.find("a", href=True)
        if not a:
            continue
        date_el = row.find(attrs={"class": lambda c: c and "date" in c}) or row.find("time")
        speaker_el = row.find(attrs={"class": lambda c: c and "speaker" in c})
        title = a.get_text(strip=True)
        items.append(
            {
                "url": urljoin(base_url, a["href"]),
                "date": (date_el.get_text(strip=True) if date_el else ""),
                "speaker": (speaker_el.get_text(strip=True) if speaker_el else ""),
                "title": title,
            }
        )

    # Fallback: anchors directly linking to /speech/ pages
    if not items:
        for a in soup.find_all("a", href=True):
            if "/speech/" in a["href"]:
                items.append(
                    {
                        "url": urljoin(base_url, a["href"]),
                        "date": "",
                        "speaker": "",
                        "title": a.get_text(strip=True),
                    }
                )
    return items


def parse_speech(html: str) -> dict[str, Any]:
    """Parse a speech body page into {speaker, date, venue, title, text}."""
    soup = BeautifulSoup(html, "html.parser")

    def _txt(sel: str) -> str:
        el = soup.select_one(sel)
        return el.get_text(" ", strip=True) if el else ""

    title = _txt("h3.title") or _txt("h1") or _txt("title")
    speaker = _txt(".speaker") or _txt("p.speaker")
    date = _txt(".article__time") or _txt("time") or _txt(".date")
    venue = _txt(".location") or _txt("p.location")

    article = soup.select_one("#article") or soup.select_one(".col-md-8") or soup.body
    paras = []
    if article is not None:
        for p in article.find_all("p"):
            t = p.get_text(" ", strip=True)
            if t:
                paras.append(t)
    text = "\n".join(paras)

    return {"title": title, "speaker": speaker, "date": date, "venue": venue, "text": text}


def to_utterance(listing_item: dict[str, Any], body: dict[str, Any]) -> Utterance | None:
    """Combine listing + body into an Utterance, filtered by roster."""
    name = body.get("speaker") or listing_item.get("speaker") or ""
    entry = roster.match(name)
    if entry is None:
        return None
    date = body.get("date") or listing_item.get("date") or ""
    return Utterance(
        speaker=entry.name,
        date=_normalize_date(date),
        text=body.get("text", ""),
        url=listing_item["url"],
        role=entry.role,
        is_voting=entry.is_voting,
        source_type="speech",
        venue=body.get("venue") or None,
        is_prepared=True,
    )


def _normalize_date(raw: str) -> str:
    """Best-effort date normalization to YYYY-MM-DD; passthrough on failure."""
    raw = (raw or "").strip()
    if not raw:
        return ""
    from datetime import datetime

    for fmt in ("%Y-%m-%d", "%B %d, %Y", "%b %d, %Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(raw, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return raw


def ingest_from_html(
    listing_html: str,
    body_htmls: dict[str, str],
    db_path: str | Path | None = None,
) -> int:
    """Network-free ingest: parse provided HTML and upsert eligible speeches.

    ``body_htmls`` maps url -> saved body HTML. Returns count of new rows.
    This is the dry-run path used in tests.
    """
    db.init_db(db_path)
    listing = parse_listing(listing_html)
    utts: list[Utterance] = []
    for item in listing:
        html = body_htmls.get(item["url"])
        if html is None:
            continue
        utt = to_utterance(item, parse_speech(html))
        if utt is not None:
            utts.append(utt)
    with db.connect(db_path) as conn:
        return db.upsert_utterances(conn, utts)


def crawl(
    listing_url: str = DEFAULT_LISTING,
    db_path: str | Path | None = None,
    limit: int | None = None,
) -> int:  # pragma: no cover - network IO, user-run
    """Live crawl (user-run). Idempotent: skips urls already in the DB."""
    from .http import fetch

    db.init_db(db_path)
    listing = parse_listing(fetch(listing_url))
    new = 0
    with db.connect(db_path) as conn:
        eligible: Iterable[dict[str, Any]] = (
            i for i in listing if (i.get("speaker") == "" or roster.is_eligible(i["speaker"]))
        )
        for i, item in enumerate(eligible):
            if limit is not None and i >= limit:
                break
            if db.has_url(conn, item["url"]):
                log.info("skip (already stored) %s", item["url"])
                continue
            utt = to_utterance(item, parse_speech(fetch(item["url"])))
            if utt is not None and db.upsert_utterance(conn, utt):
                new += 1
    log.info("crawl added %d new speeches", new)
    return new
