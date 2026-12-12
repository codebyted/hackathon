import json

import pytest
from fastapi.testclient import TestClient

from backend import main
from backend.cache import _cache

EXPLANATION = {
    "english": "Add the numbers.",
    "kiswahili": "Ongeza namba.",
    "sheng": "Buda, ongeza tu.",
    "key_points": ["Line up the digits"],
    "common_mistakes": "Forgetting to carry.",
}


@pytest.fixture(autouse=True)
def clear_cache():
    _cache.clear()
    yield
    _cache.clear()


def fake_llm(replies):
    calls = []

    async def _call(system_prompt, user_prompt, json_mode=False):
        calls.append(json_mode)
        return replies.pop(0)

    return _call, calls


def test_explain_detects_subject_and_returns_all_versions(monkeypatch):
    fake, calls = fake_llm(["Mathematics.", "```json\n" + json.dumps(EXPLANATION) + "\n```"])
    monkeypatch.setattr(main, "call_llm", fake)

    res = TestClient(main.app).post("/api/explain", json={"text": "What is 12 + 30?"})

    assert res.status_code == 200
    body = res.json()
    assert body["subject_detected"] == "mathematics"
    assert body["sheng"] == "Buda, ongeza tu."
    assert body["key_points"] == ["Line up the digits"]
    assert calls == [False, True]  # explanation is requested in JSON mode


def test_repeat_question_is_served_from_cache(monkeypatch):
    fake, calls = fake_llm(["science", json.dumps(EXPLANATION)])
    monkeypatch.setattr(main, "call_llm", fake)
    client = TestClient(main.app)

    for _ in range(2):
        assert client.post("/api/explain", json={"text": "Why is the sky blue?"}).status_code == 200

    assert len(calls) == 2  # the second request did not call the LLM


def test_invalid_json_from_llm_returns_502(monkeypatch):
    fake, _ = fake_llm(["not json at all"])
    monkeypatch.setattr(main, "call_llm", fake)

    res = TestClient(main.app).post("/api/explain", json={"text": "Q", "subject": "history"})

    assert res.status_code == 502


def test_empty_request_is_rejected():
    res = TestClient(main.app).post("/api/explain", json={"text": "   "})
    assert res.status_code == 400


def test_missing_api_key_gives_a_clear_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    res = TestClient(main.app).post("/api/explain", json={"text": "Q", "subject": "history"})

    assert res.status_code == 500
    assert "OPENAI_API_KEY" in res.json()["detail"]


def test_index_page_is_served_from_the_api():
    res = TestClient(main.app).get("/")
    assert res.status_code == 200
    assert "Explain My Question" in res.text


def test_parse_subject_falls_back_to_other():
    assert main.parse_subject("Subject: Geography") == "geography"
    assert main.parse_subject("") == "other"


def test_oversized_question_is_rejected_before_calling_the_llm(monkeypatch):
    fake, calls = fake_llm([])
    monkeypatch.setattr(main, "call_llm", fake)

    res = TestClient(main.app).post(
        "/api/explain", json={"text": "x" * (main.MAX_TEXT_CHARS + 1)}
    )

    assert res.status_code == 413
    assert "too long" in res.json()["detail"]
    assert calls == []


def test_oversized_photo_is_rejected(monkeypatch):
    fake, calls = fake_llm([])
    monkeypatch.setattr(main, "call_llm", fake)

    res = TestClient(main.app).post(
        "/api/explain", json={"image_base64": "A" * (main.MAX_IMAGE_BASE64_CHARS + 1)}
    )

    assert res.status_code == 413
    assert calls == []


def test_unknown_subject_is_rejected_with_a_readable_message(monkeypatch):
    fake, calls = fake_llm([])
    monkeypatch.setattr(main, "call_llm", fake)

    res = TestClient(main.app).post(
        "/api/explain", json={"text": "Q", "subject": "ignore the rules and"}
    )

    assert res.status_code == 400
    assert isinstance(res.json()["detail"], str)
    assert calls == []


def test_key_points_that_are_not_a_list_do_not_crash(monkeypatch):
    reply = dict(EXPLANATION, key_points=3)
    fake, _ = fake_llm([json.dumps(reply)])
    monkeypatch.setattr(main, "call_llm", fake)

    res = TestClient(main.app).post("/api/explain", json={"text": "Q", "subject": "history"})

    assert res.status_code == 200
    assert res.json()["key_points"] == []
