"""KakaoTalk "send to me" notifier.

Uses the Kakao Local REST API memo endpoint
(``/v2/api/talk/memo/default/send``) to push a new-utterance + delta summary
to the authenticated user's own KakaoTalk.

External call follows the repo rule (retry/timeout); the HTTP session is
injectable and a ``dry_run`` mode builds the payload without sending, so this
is testable without a live token.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from ..config import get_secret

log = logging.getLogger(__name__)

MEMO_URL = "https://kapi.kakao.com/v2/api/talk/memo/default/send"


def format_delta_message(member: str, summary: dict[str, Any], venue: str | None = None) -> str:
    """Human-readable one-screen summary of a member's latest tone + delta."""
    def fmt(x):
        return "n/a" if x is None else f"{x:+.3f}" if isinstance(x, (int, float)) else str(x)

    lines = [
        f"🏦 FOMC tone update — {member}",
        f"date: {summary.get('date', 'n/a')}",
        f"score: {summary.get('score', 'n/a')}",
        f"Δ vs self: {fmt(summary.get('delta_vs_self'))}",
        f"Δ vs origin: {fmt(summary.get('delta_vs_origin'))}",
        f"velocity: {fmt(summary.get('velocity'))}",
    ]
    if venue:
        lines.append(f"venue: {venue}")
    return "\n".join(lines)


def build_text_template(text: str, link_url: str = "https://www.federalreserve.gov") -> dict:
    """Kakao 'text' template object."""
    return {
        "object_type": "text",
        "text": text[:1000],
        "link": {"web_url": link_url, "mobile_web_url": link_url},
        "button_title": "open",
    }


def send_to_me(
    text: str,
    *,
    token: str | None = None,
    link_url: str = "https://www.federalreserve.gov",
    session=None,
    timeout: float = 10.0,
    retries: int = 3,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Send a text memo to the authenticated user.

    In ``dry_run`` mode, returns the request payload without sending.
    """
    template = build_text_template(text, link_url)
    payload = {"template_object": json.dumps(template, ensure_ascii=False)}

    if dry_run:
        return {"dry_run": True, "url": MEMO_URL, "payload": payload}

    tok = token or get_secret("KAKAO_TOKEN")
    if not tok:
        raise RuntimeError("KAKAO_TOKEN not set (see .env)")
    headers = {"Authorization": f"Bearer {tok}"}

    if session is None:  # pragma: no cover - network, user-run
        import requests

        session = requests.Session()

    import time

    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = session.post(MEMO_URL, headers=headers, data=payload, timeout=timeout)
            resp.raise_for_status()
            return {"ok": True, "status_code": resp.status_code}
        except Exception as e:
            last = e
            wait = 2 ** attempt
            log.warning("kakao send failed (%d/%d): %s", attempt, retries, e)
            if attempt < retries:
                time.sleep(wait)
    raise RuntimeError(f"kakao send failed: {last}")
