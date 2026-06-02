"""T4.2 DoD: dummy message send succeeds (dry-run + fake session)."""
from __future__ import annotations

import json
from types import SimpleNamespace

from fomc.notify import kakao


def test_format_delta_message():
    summary = {"date": "2024-03-20", "score": 0.72, "delta_vs_self": 0.15,
               "delta_vs_origin": 0.20, "velocity": 0.05}
    msg = kakao.format_delta_message("Christopher Waller", summary, venue="NY")
    assert "Christopher Waller" in msg
    assert "+0.150" in msg
    assert "venue: NY" in msg


def test_dry_run_payload():
    out = kakao.send_to_me("hello", dry_run=True)
    assert out["dry_run"] is True
    template = json.loads(out["payload"]["template_object"])
    assert template["object_type"] == "text"
    assert template["text"] == "hello"


def test_send_with_fake_session():
    posted = {}

    def fake_post(url, headers=None, data=None, timeout=None):
        posted["url"] = url
        posted["auth"] = headers["Authorization"]
        posted["data"] = data
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None)

    session = SimpleNamespace(post=fake_post)
    out = kakao.send_to_me("dummy", token="abc123", session=session)
    assert out == {"ok": True, "status_code": 200}
    assert posted["url"] == kakao.MEMO_URL
    assert posted["auth"] == "Bearer abc123"
    assert "template_object" in posted["data"]
