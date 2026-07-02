"""
Helpers around re-deriving accumulated constraints from a stateless
conversation history.

The PRIMARY mechanism for constraint accumulation is the classifier LLM
call (see orchestrator.py / prompts.CLASSIFY_SYSTEM_PROMPT): because the
API is stateless, we hand it the FULL message history every single turn
and ask it to output the complete, merged constraint set from scratch.
This is simpler and more robust than trying to diff/patch a constraints
object across turns, and it self-heals if a previous turn's extraction
was imperfect.

This module provides a lightweight, LLM-free FALLBACK used only if the
classifier call fails or times out (see orchestrator.call_with_fallback),
so the service degrades gracefully instead of crashing.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

DEFAULT_CONSTRAINTS: Dict[str, Any] = {
    "role_or_skills": "",
    "seniority": None,
    "test_types_wanted": [],
    "max_duration_minutes": None,
    "remote_required": None,
    "adaptive_required": None,
    "languages": [],
    "other_notes": "",
}

_SENIORITY_KEYWORDS = {
    "entry-level": ["entry level", "entry-level", "fresher", "junior"],
    "graduate": ["graduate", "campus hire", "new grad"],
    "mid-professional": ["mid-level", "mid level", "mid-professional", "4 years", "3 years", "5 years"],
    "manager": ["manager", "supervisor", "team lead"],
    "director": ["director"],
    "executive": ["executive", "cxo", "c-suite", "vp", "chief"],
}

_DURATION_RE = re.compile(r"(\d+)\s*(?:min|minute|mins|minutes)", re.IGNORECASE)


def naive_extract(all_user_text: str) -> Dict[str, Any]:
    """Very rough keyword-based fallback extraction (no LLM). Used only
    if the classifier LLM call errors out, so the agent can still ask a
    sensible clarifying question instead of failing the whole request."""
    text_lower = all_user_text.lower()
    constraints = dict(DEFAULT_CONSTRAINTS)
    constraints["role_or_skills"] = all_user_text.strip()[:300]

    for level, keywords in _SENIORITY_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            constraints["seniority"] = level
            break

    duration_match = _DURATION_RE.search(text_lower)
    if duration_match:
        constraints["max_duration_minutes"] = int(duration_match.group(1))

    if "remote" in text_lower:
        constraints["remote_required"] = True
    if "adaptive" in text_lower:
        constraints["adaptive_required"] = True

    return constraints


def concat_user_messages(messages: List[Dict[str, str]]) -> str:
    return "\n".join(m["content"] for m in messages if m.get("role") == "user")
