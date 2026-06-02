"""GPT-based scorers (main): GPT-judge and logit-judge.

GPT-judge  : OpenAI structured JSON output -> {score in [0,1], rationale}.
logit-judge: continuous score from logprobs of "Hawkish"/"Dovish" tokens.

Both:
- cache results on disk (keyed by scorer+model+text) to avoid duplicate calls,
- retry with backoff + timeout,
- are injectable (pass a ``client``) so tests never hit the network.

Score convention: 1 = hawkish, 0 = dovish, 0.5 = neutral.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

from ..config import get_secret

log = logging.getLogger(__name__)

GPT_JUDGE = "gpt-judge"
LOGIT_JUDGE = "logit-judge"
DEFAULT_MODEL = "gpt-4o-mini"  # pilot default (cheap)

_SYSTEM = (
    "You are an expert analyst of U.S. Federal Reserve (FOMC) monetary-policy "
    "communication. Classify how HAWKISH vs DOVISH a statement is. "
    "Hawkish = favors tighter policy / higher rates / inflation-fighting. "
    "Dovish = favors looser policy / lower rates / supporting growth-employment."
)

_JUDGE_INSTRUCTION = (
    "Return ONLY JSON: {\"score\": <float 0..1, 1=hawkish, 0=dovish, 0.5=neutral>, "
    "\"rationale\": <one short sentence>}. Statement:\n"
)

_LOGIT_INSTRUCTION = (
    "Answer with exactly ONE word: Hawkish, Dovish, or Neutral. Statement:\n"
)


def _cache_dir() -> Path:
    d = Path(".judge_cache")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cache_key(scorer: str, model: str, text: str) -> str:
    h = hashlib.sha256(f"{scorer}|{model}|{text}".encode()).hexdigest()
    return h


def _cache_get(scorer: str, model: str, text: str) -> dict[str, Any] | None:
    p = _cache_dir() / f"{_cache_key(scorer, model, text)}.json"
    if p.exists():
        return json.loads(p.read_text())
    return None


def _cache_put(scorer: str, model: str, text: str, value: dict[str, Any]) -> None:
    p = _cache_dir() / f"{_cache_key(scorer, model, text)}.json"
    p.write_text(json.dumps(value))


def _get_client(client):
    if client is not None:
        return client
    from openai import OpenAI  # lazy

    key = get_secret("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY not set (see .env)")
    return OpenAI(api_key=key)


def _with_retry(fn, retries: int = 3, timeout: float = 30.0):
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return fn(timeout)
        except Exception as e:  # pragma: no cover - exercised via fake in tests
            last = e
            wait = 2 ** attempt
            log.warning("judge call failed (%d/%d): %s; retry in %ds", attempt, retries, e, wait)
            time.sleep(wait if attempt < retries else 0)
    raise RuntimeError(f"judge call failed: {last}")


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


class GPTJudge:
    """Structured-JSON hawkish/dovish scorer."""

    name = GPT_JUDGE

    def __init__(self, client=None, model: str = DEFAULT_MODEL, use_cache: bool = True):
        self._client = client
        self.model = model
        self.use_cache = use_cache

    def _client_obj(self):
        return _get_client(self._client)

    def score(self, text: str) -> dict[str, Any]:
        if self.use_cache:
            cached = _cache_get(self.name, self.model, text)
            if cached is not None:
                return cached

        def call(timeout):
            return self._client_obj().chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user", "content": _JUDGE_INSTRUCTION + text},
                ],
                response_format={"type": "json_object"},
                temperature=0,
                timeout=timeout,
            )

        resp = _with_retry(call)
        content = resp.choices[0].message.content
        data = json.loads(content)
        result = {
            "score": _clamp01(data.get("score", 0.5)),
            "rationale": str(data.get("rationale", ""))[:500],
        }
        if self.use_cache:
            _cache_put(self.name, self.model, text, result)
        return result


class LogitJudge:
    """Continuous score from first-token logprobs of Hawkish/Dovish/Neutral."""

    name = LOGIT_JUDGE

    def __init__(self, client=None, model: str = DEFAULT_MODEL, use_cache: bool = True):
        self._client = client
        self.model = model
        self.use_cache = use_cache

    def _client_obj(self):
        return _get_client(self._client)

    @staticmethod
    def _score_from_logprobs(token_logprobs: dict[str, float]) -> float:
        """token_logprobs maps a leading word -> logprob. Convert to [0,1]."""
        probs = {k.strip().lower(): math.exp(v) for k, v in token_logprobs.items()}
        h = sum(p for k, p in probs.items() if k.startswith("hawk"))
        d = sum(p for k, p in probs.items() if k.startswith("dov"))
        if h + d == 0:
            return 0.5
        return _clamp01(h / (h + d))

    def score(self, text: str) -> dict[str, Any]:
        if self.use_cache:
            cached = _cache_get(self.name, self.model, text)
            if cached is not None:
                return cached

        def call(timeout):
            return self._client_obj().chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user", "content": _LOGIT_INSTRUCTION + text},
                ],
                max_tokens=1,
                temperature=0,
                logprobs=True,
                top_logprobs=10,
                timeout=timeout,
            )

        resp = _with_retry(call)
        top = resp.choices[0].logprobs.content[0].top_logprobs
        token_logprobs = {t.token: t.logprob for t in top}
        result = {"score": self._score_from_logprobs(token_logprobs), "rationale": ""}
        if self.use_cache:
            _cache_put(self.name, self.model, text, result)
        return result


def score_and_store(
    conn,
    url_hash: str,
    text: str,
    scorer,
    sentence_idx: int = -1,
) -> float:
    """Score ``text`` with ``scorer`` and upsert into the scores table."""
    from datetime import UTC, datetime

    from ..db import upsert_score

    out = scorer.score(text)
    upsert_score(
        conn,
        url_hash=url_hash,
        scorer=scorer.name,
        score=out["score"],
        sentence_idx=sentence_idx,
        rationale=out.get("rationale", ""),
        created_at=datetime.now(UTC).isoformat(),
    )
    return out["score"]
