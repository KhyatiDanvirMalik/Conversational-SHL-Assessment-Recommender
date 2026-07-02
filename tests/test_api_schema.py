"""
Hard-eval-style tests: every response the API can produce must satisfy the exact ChatResponse schema (reply: str, recommendations: list[0..10], end_of_conversation: bool), and /health must return {"status": "ok"}.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models.schemas import ChatResponse, Recommendation

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_chat_rejects_empty_messages():
    resp = client.post("/chat", json={"messages": []})
    assert resp.status_code == 422  # pydantic validation error


def test_chat_response_schema_on_clarify(monkeypatch, fake_llm):
    fake_llm.set_responses({
        "intent": "clarify",
        "reason": "",
        "constraints": {},
        "search_query": "",
        "ready_to_recommend": False,
        "clarifying_question": "What role is this for?",
        "end_of_conversation": False,
    })
    resp = client.post("/chat", json={"messages": [{"role": "user", "content": "I need an assessment"}]})
    assert resp.status_code == 200
    body = resp.json()
    parsed = ChatResponse(**body)  # raises if schema violated
    assert parsed.recommendations == []
    assert isinstance(parsed.reply, str) and parsed.reply


def test_recommendation_count_bounds():
    # Directly validate the pydantic model accepts 1..10 recommendations
    recs = [Recommendation(name=f"Test {i}", url=f"https://x.com/{i}", test_type="K") for i in range(10)]
    resp = ChatResponse(reply="ok", recommendations=recs, end_of_conversation=True)
    assert len(resp.recommendations) == 10


def test_turn_cap_enforced(fake_llm):
    # 8 messages already present -> the 9th call should hit the turn cap
    # BEFORE any LLM call is made (fake_llm has zero canned responses queued).
    messages = []
    for i in range(8):
        role = "user" if i % 2 == 0 else "assistant"
        messages.append({"role": role, "content": f"turn {i}"})
    resp = client.post("/chat", json={"messages": messages})
    assert resp.status_code == 200
    body = resp.json()
    assert body["end_of_conversation"] is True
