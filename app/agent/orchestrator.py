"""
Main conversational turn loop.

Pipeline per call to /chat:
  0. Enforce the 8-turn cap (hard eval requirement).
  1. Fast regex guardrail check on the latest user message (guardrails.py).
  2. LLM call #1 -- classify intent + re-derive accumulated constraints
     from the FULL stateless history (intent_classifier.py).
  3. If intent is refuse -> canned refusal, recommendations=[].
     If intent is clarify -> return the clarifying question, recommendations=[].
     If intent is recommend/refine/compare -> retrieve grounded catalog
     chunks (retrieval/retriever.py), then LLM call #2 composes the reply
     and selects which retrieved items to keep (agent/prompts.py).
  4. The final `recommendations` array is built by CODE from entity_ids
     the composer selected -- never from free-form LLM text -- so a URL
     that isn't in our catalog can never leak into a response.

Both LLM calls run under a timeout; if either fails, we degrade to a
safe, schema-valid response rather than raising a 500.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

from app.agent import guardrails, prompts
from app.agent.intent_classifier import classify
from app.agent.llm_client import LLMError, call_llm_json
from app.config import get_settings
from app.models.schemas import ChatResponse, Recommendation
from app.retrieval.query_expansion import expand_soft_skill_query
from app.retrieval.retriever import get_by_entity_ids, retrieve

logger = logging.getLogger(__name__)

_settings = get_settings()

_TURN_CAP_MESSAGE = (
    "We've covered a lot of ground -- here's where things stand. Feel free "
    "to start a new conversation if you'd like to explore further options."
)

_GENERIC_FALLBACK_REPLY = (
    "Sorry, I ran into a hiccup processing that. Could you tell me the role "
    "or skills you're hiring for, and I'll suggest some SHL assessments?"
)


def _messages_to_dicts(messages) -> List[Dict[str, str]]:
    out = []
    for m in messages:
        if isinstance(m, dict):
            out.append({"role": m["role"], "content": m["content"]})
        else:
            out.append({"role": m.role, "content": m.content})
    return out


def _entry_to_recommendation(entry: Dict[str, Any]) -> Recommendation:
    return Recommendation(
        name=entry.get("name", "Unknown"),
        url=entry.get("link") or entry.get("url", ""),
        test_type=entry.get("test_type", ""),
    )


async def _compose_reply(
    messages: List[Dict[str, str]],
    constraints: Dict[str, Any],
    candidates: List[Dict[str, Any]],
) -> Dict[str, Any]:
    history_text = prompts.render_history(messages)
    # Trim candidate payload to only the fields the composer actually needs
    # (keeps the prompt small + fast, and prevents it from parroting back
    # internal fields like scraped_at).
    trimmed = [
        {
            "entity_id": str(c.get("entity_id")),
            "name": c.get("name"),
            "url": c.get("link") or c.get("url"),
            "test_type": c.get("test_type"),
            "duration": c.get("duration"),
            "languages": c.get("languages"),
            "remote": c.get("remote"),
            "adaptive": c.get("adaptive"),
            "job_levels": c.get("job_levels"),
            "description": (c.get("description") or "")[:400],
        }
        for c in candidates
    ]
    import json as _json

    user_prompt = prompts.build_compose_user_prompt(
        history_text,
        _json.dumps(constraints, ensure_ascii=False),
        _json.dumps(trimmed, ensure_ascii=False),
    )
    return await call_llm_json(prompts.COMPOSE_SYSTEM_PROMPT, user_prompt)


async def handle_chat(messages_in) -> ChatResponse:
    messages = _messages_to_dicts(messages_in)

    # --- 0. Turn cap -------------------------------------------------------
    if len(messages) >= _settings.max_turns:
        return ChatResponse(
            reply=_TURN_CAP_MESSAGE,
            recommendations=[],
            end_of_conversation=True,
        )

    latest_user_msg = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")

    # --- 1. Fast guardrail check --------------------------------------------
    guard = guardrails.check_message(latest_user_msg)
    if guard.triggered:
        return ChatResponse(
            reply=guardrails.refusal_for(guard.reason or "off_topic"),
            recommendations=[],
            end_of_conversation=False,
        )

    # --- 2. Classify intent + constraints -----------------------------------
    classification = await classify(messages)
    intent = classification.get("intent", "clarify")

    if intent == "refuse":
        reason = classification.get("reason") or "off_topic"
        return ChatResponse(
            reply=guardrails.refusal_for(reason),
            recommendations=[],
            end_of_conversation=bool(classification.get("end_of_conversation", False)),
        )

    if intent == "clarify":
        question = classification.get("clarifying_question") or (
            "Could you tell me more about the role, skills, or level you're "
            "hiring for so I can suggest the right assessments?"
        )
        return ChatResponse(reply=question, recommendations=[], end_of_conversation=False)

    # intent in {"recommend", "refine", "compare"} -> retrieve + compose
    constraints = classification.get("constraints", {})
    search_query = classification.get("search_query") or constraints.get("role_or_skills", "")

    # Retrieval is faceted on purpose: role/skills and behavioral/contextual
    # notes (e.g. "works with stakeholders") often pull toward very
    # different parts of the catalog (Knowledge & Skills vs. Personality &
    # Behavior). Searching each facet separately and merging by rank (see
    # retriever.retrieve) stops one keyword-dense facet from crowding out
    # a genuinely relevant but weaker-matching one.
    other_notes = constraints.get("other_notes", "") or ""
    role_text = constraints.get("role_or_skills", "") or ""
    extra_queries = [role_text, other_notes]

    # Bridge the TF-IDF vocabulary gap for soft-skill phrasing (see
    # query_expansion.py docstring): "stakeholders"/"communication"/etc.
    # share almost no vocabulary with how SHL describes its personality
    # assessments, so a plain query for those words returns nothing at
    # all. This adds one extra facet in catalog-native vocabulary when a
    # known soft-skill phrase is present anywhere in what's been said.
    soft_skill_query = expand_soft_skill_query(f"{search_query} {role_text} {other_notes}")
    if soft_skill_query:
        extra_queries.append(soft_skill_query)

    if constraints.get("test_types_wanted"):
        extra_queries.append(" ".join(constraints["test_types_wanted"]))

    try:
        candidates = retrieve(
            search_query,
            constraints=constraints,
            top_k=_settings.retrieval_candidate_k,
            extra_queries=extra_queries,
        )
    except FileNotFoundError as exc:
        logger.error("Retrieval index missing: %s", exc)
        return ChatResponse(reply=_GENERIC_FALLBACK_REPLY, recommendations=[], end_of_conversation=False)

    if not candidates:
        return ChatResponse(
            reply=(
                "I couldn't find any SHL assessments matching that in the "
                "catalog. Could you rephrase the role or skills, or loosen "
                "any constraints (duration, language, remote)?"
            ),
            recommendations=[],
            end_of_conversation=False,
        )

    try:
        composed = await _compose_reply(messages, constraints, candidates)
    except LLMError as exc:
        logger.warning("Composer LLM failed, falling back to raw candidates: %s", exc)
        top = candidates[: _settings.max_recommendations]
        return ChatResponse(
            reply="Here are some SHL assessments that match what you're looking for.",
            recommendations=[_entry_to_recommendation(c) for c in top],
            end_of_conversation=False,
        )

    selected_ids = composed.get("selected_entity_ids") or []
    selected_ids = [str(x) for x in selected_ids][: _settings.max_recommendations]
    selected_entries = get_by_entity_ids(selected_ids)

    # Guard against the composer selecting ids outside the retrieved set
    # (shouldn't happen since we only show it `candidates`, but defense
    # in depth against a hallucinated id matching something unrelated).
    candidate_ids = {str(c.get("entity_id")) for c in candidates}
    selected_entries = [e for e in selected_entries if str(e.get("entity_id")) in candidate_ids]

    reply_text = composed.get("reply") or "Here's what I found."
    end_flag = bool(classification.get("end_of_conversation", False))

    return ChatResponse(
        reply=reply_text,
        recommendations=[_entry_to_recommendation(e) for e in selected_entries],
        end_of_conversation=end_flag,
    )
