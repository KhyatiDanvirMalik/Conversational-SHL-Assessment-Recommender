"""
Unit tests for the four required conversational behaviors: clarify, recommend, refine, compare. Uses fake_catalog_index + fake_llm fixtures so no real network/LLM calls happen.
"""
from __future__ import annotations

import pytest

from app.agent.orchestrator import handle_chat


@pytest.mark.asyncio
async def test_clarify_on_vague_first_turn(fake_llm):
    fake_llm.set_responses({
        "intent": "clarify",
        "reason": "",
        "constraints": {},
        "search_query": "",
        "ready_to_recommend": False,
        "clarifying_question": "What role or skills are you hiring for?",
        "end_of_conversation": False,
    })
    resp = await handle_chat([{"role": "user", "content": "I need an assessment"}])
    assert resp.recommendations == []
    assert "role" in resp.reply.lower() or "skill" in resp.reply.lower()
    assert resp.end_of_conversation is False


@pytest.mark.asyncio
async def test_recommend_returns_grounded_items(fake_catalog_index, fake_llm):
    fake_llm.set_responses(
        {
            "intent": "recommend",
            "reason": "",
            "constraints": {"role_or_skills": "Java developer", "test_types_wanted": ["K"]},
            "search_query": "Java developer knowledge test",
            "ready_to_recommend": True,
            "clarifying_question": "",
            "end_of_conversation": False,
        },
        {
            "reply": "Here is a Java assessment that fits.",
            "selected_entity_ids": ["1001"],
        },
    )
    resp = await handle_chat([{"role": "user", "content": "Hiring a Java developer"}])
    assert len(resp.recommendations) == 1
    assert resp.recommendations[0].name == "Java 8 (New)"
    assert resp.recommendations[0].url.startswith("https://www.shl.com/")


@pytest.mark.asyncio
async def test_recommend_never_invents_urls(fake_catalog_index, fake_llm):
    """Composer 'hallucinates' an entity_id not in the retrieved set --
    orchestrator must drop it rather than surface a fabricated item."""
    fake_llm.set_responses(
        {
            "intent": "recommend",
            "reason": "",
            "constraints": {"role_or_skills": "Java developer"},
            "search_query": "Java developer",
            "ready_to_recommend": True,
            "clarifying_question": "",
            "end_of_conversation": False,
        },
        {
            "reply": "Here you go.",
            "selected_entity_ids": ["1001", "9999-does-not-exist"],
        },
    )
    resp = await handle_chat([{"role": "user", "content": "Hiring a Java developer"}])
    ids_returned = {r.name for r in resp.recommendations}
    assert "9999-does-not-exist" not in ids_returned
    assert all(r.url.startswith("https://www.shl.com/") for r in resp.recommendations)


@pytest.mark.asyncio
async def test_refine_merges_constraints(fake_catalog_index, fake_llm):
    fake_llm.set_responses(
        {
            "intent": "refine",
            "reason": "",
            "constraints": {"role_or_skills": "sales team", "test_types_wanted": ["P"]},
            "search_query": "personality assessment for sales",
            "ready_to_recommend": True,
            "clarifying_question": "",
            "end_of_conversation": False,
        },
        {
            "reply": "Added a personality assessment to the shortlist.",
            "selected_entity_ids": ["1002"],
        },
    )
    resp = await handle_chat(
        [
            {"role": "user", "content": "We need something for our sales team"},
            {"role": "assistant", "content": "Here are some options..."},
            {"role": "user", "content": "Actually, add a personality test too"},
        ]
    )
    assert any(r.test_type == "P" for r in resp.recommendations)


@pytest.mark.asyncio
async def test_compare_uses_grounded_descriptions(fake_catalog_index, fake_llm):
    fake_llm.set_responses(
        {
            "intent": "compare",
            "reason": "",
            "constraints": {"role_or_skills": "leadership"},
            "search_query": "OPQ32r vs Global Skills Assessment",
            "ready_to_recommend": True,
            "clarifying_question": "",
            "end_of_conversation": True,
        },
        {
            "reply": "OPQ32r measures personality/behaviour; GSA measures self-reported skills.",
            "selected_entity_ids": ["1002", "1003"],
        },
    )
    resp = await handle_chat(
        [{"role": "user", "content": "What's the difference between OPQ32r and Global Skills Assessment?"}]
    )
    names = {r.name for r in resp.recommendations}
    assert "Occupational Personality Questionnaire OPQ32r" in names
    assert "Global Skills Assessment" in names
    assert resp.end_of_conversation is True
