"""T2.1 DoD: caching (no duplicate calls) + hawk/dove direction, via fakes."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from fomc.score import judge


@pytest.fixture(autouse=True)
def _tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "_cache_dir", lambda: tmp_path)


class FakeJSONClient:
    """Mimics client.chat.completions.create for the JSON judge."""

    def __init__(self, score, rationale="because"):
        self.calls = 0
        self._payload = json.dumps({"score": score, "rationale": rationale})
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        msg = SimpleNamespace(content=self._payload)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class FakeLogitClient:
    def __init__(self, token_logprobs: dict[str, float]):
        self.calls = 0
        self._tl = token_logprobs
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        top = [SimpleNamespace(token=k, logprob=v) for k, v in self._tl.items()]
        content = [SimpleNamespace(top_logprobs=top)]
        lp = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(logprobs=lp)])


def test_gpt_judge_direction_and_cache():
    fake = FakeJSONClient(score=0.85)
    j = judge.GPTJudge(client=fake, model="test")
    out = j.score("Inflation too high; keep policy restrictive.")
    assert out["score"] == 0.85
    assert out["rationale"] == "because"
    # second call hits cache -> no extra API call
    j.score("Inflation too high; keep policy restrictive.")
    assert fake.calls == 1


def test_gpt_judge_clamps():
    j = judge.GPTJudge(client=FakeJSONClient(score=1.7), model="test")
    assert j.score("x")["score"] == 1.0


def test_logit_judge_hawkish():
    import math

    tl = {"Hawkish": math.log(0.7), "Dovish": math.log(0.2), "Neutral": math.log(0.1)}
    j = judge.LogitJudge(client=FakeLogitClient(tl), model="test")
    out = j.score("We must hike rates.")
    assert out["score"] > 0.5  # 0.7/(0.7+0.2)


def test_logit_judge_dovish():
    import math

    tl = {"Hawkish": math.log(0.1), "Dovish": math.log(0.8), "Neutral": math.log(0.1)}
    j = judge.LogitJudge(client=FakeLogitClient(tl), model="test")
    assert j.score("Time to cut rates and ease.")["score"] < 0.5


def test_score_from_logprobs_neutral_when_no_signal():
    assert judge.LogitJudge._score_from_logprobs({"Neutral": -0.1}) == 0.5


def test_score_and_store(tmp_path):
    from fomc import db

    dbp = tmp_path / "t.db"
    db.init_db(dbp)
    from fomc.normalize.schema import Utterance

    utt = Utterance(speaker="Powell", date="2024-01-01", text="x", url="http://a")
    with db.connect(dbp) as conn:
        db.upsert_utterance(conn, utt)
        j = judge.GPTJudge(client=FakeJSONClient(score=0.6), model="test")
        s = judge.score_and_store(conn, utt.url_hash, "hawkish text", j)
        assert s == 0.6
        row = conn.execute(
            "SELECT score, scorer FROM scores WHERE url_hash=?", (utt.url_hash,)
        ).fetchone()
    assert row["scorer"] == "gpt-judge"
    assert abs(row["score"] - 0.6) < 1e-9
