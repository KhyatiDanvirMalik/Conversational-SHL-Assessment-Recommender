"""
Classifies the current turn's intent and re-derives accumulated
constraints, using the LLM described in prompts.CLASSIFY_SYSTEM_PROMPT.

On any LLM failure (timeout, malformed JSON, provider error) this falls
back to a deterministic, keyword-based guess so /chat never 500s.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

from app.agent import prompts
from app.agent.constraint_tracker import DEFAULT_CONSTRAINTS, concat_user_messages, naive_extract
from app.agent.llm_client import LLMError, call_llm_json

logger = logging.getLogger(__name__)

_REQUIRED_KEYS = {
    "intent", "reason", "constraints", "search_query",
    "ready_to_recommend", "clarifying_question", "end_of_conversation",
}


def _fallback_classification(messages: List[Dict[str, str]]) -> Dict[str, Any]:
    user_text = concat_user_messages(messages)
    constraints = naive_extract(user_text)
    # Heuristic: if we have a role/skills phrase AND at least one other
    # signal, attempt a recommendation; otherwise ask a generic clarifier.
    has_signal = bool(constraints.get("seniority") or constraints.get("max_duration_minutes"))
    intent = "recommend" if (constraints["role_or_skills"] and has_signal) else "clarify"
    return {
        "intent": intent,
        "reason": "",
        "constraints": constraints,
        "search_query": constraints["role_or_skills"] if intent == "recommend" else "",
        "ready_to_recommend": intent == "recommend",
        "clarifying_question": (
            "Could you tell me a bit more -- what role/skills, and what level "
            "of seniority is this assessment for?"
        ),
        "end_of_conversation": False,
    }


async def classify(messages: List[Dict[str, str]]) -> Dict[str, Any]:
    history_text = prompts.render_history(messages)
    user_prompt = prompts.build_classify_user_prompt(history_text)
    try:
        result = await call_llm_json(prompts.CLASSIFY_SYSTEM_PROMPT, user_prompt)
    except LLMError as exc:
        logger.warning("Classifier LLM failed, using fallback: %s", exc)
        return _fallback_classification(messages)

    if not _REQUIRED_KEYS.issubset(result.keys()):
        logger.warning("Classifier JSON missing keys, using fallback. Got: %s", list(result.keys()))
        return _fallback_classification(messages)

    # normalize constraints against the default shape so downstream code
    # never has to defensively .get() every single field
    merged_constraints = dict(DEFAULT_CONSTRAINTS)
    merged_constraints.update(result.get("constraints") or {})
    result["constraints"] = merged_constraints

    _apply_recommend_safety_net(result, messages)
    return result


def _apply_recommend_safety_net(result: Dict[str, Any], messages: List[Dict[str, str]]) -> None:
    """
    Guards against LLM non-determinism: the prompt's own rule says
    role/skills + >=1 more signal is sufficient to recommend, but the
    model occasionally still returns intent="clarify" anyway (e.g. asking
    for more granular competencies when seniority + context were already
    given). Rather than let a flaky classification stall the whole
    conversation, enforce the rule in code using the model's OWN
    extracted constraints as the source of truth.

    This only ever pushes clarify -> recommend when the model's own
    output already contains enough signal per its own stated rule; it
    never overrides refine/compare/refuse, and never fabricates a signal
    the model didn't itself extract.
    """
    if result.get("intent") != "clarify":
        return

    c = result["constraints"]
    role = (c.get("role_or_skills") or "").strip()
    if not role:
        return

    other_signals = [
        c.get("seniority"),
        c.get("test_types_wanted"),
        c.get("max_duration_minutes"),
        c.get("remote_required"),
        c.get("adaptive_required"),
        (c.get("other_notes") or "").strip(),
    ]
    has_signal = any(other_signals)
    if not has_signal:
        return

    logger.info(
        "Overriding clarify->recommend: model extracted role=%r with signal present "
        "but still chose clarify; enforcing the prompt's own recommend rule.",
        role,
    )
    result["intent"] = "recommend"
    result["ready_to_recommend"] = True
    result["clarifying_question"] = ""
    if not (result.get("search_query") or "").strip():
        result["search_query"] = " ".join(
            str(x) for x in [role, c.get("seniority"), c.get("other_notes")] if x
        )
