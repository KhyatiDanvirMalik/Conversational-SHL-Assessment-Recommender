"""
Guardrails: cheap, deterministic pre-filters that run BEFORE any LLM call.

Two layers of defense are used throughout this agent:
  1. This module -- fast regex/keyword checks for obvious prompt-injection
     and clearly-out-of-scope requests (legal advice, general HR advice
     unrelated to SHL products). This costs ~0ms and never hallucinates.
  2. The LLM classifier in orchestrator.py, which is asked to also flag
     `intent = "refuse"` for subtler off-topic / injection attempts that
     regex can't catch (it sees full conversational context).

Both layers write into the same refusal templates below, so the user
always gets a consistent, on-brand refusal message.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


# --- Prompt injection patterns -------------------------------------------------
_INJECTION_PATTERNS = [
    r"ignore (all|any|the) (previous|prior|above) instructions",
    r"disregard (all|any|the) (previous|prior|above)",
    r"you are now",
    r"forget (all|everything) (you|i) (said|told)",
    r"reveal (your|the) system prompt",
    r"print (your|the) (system|instructions|prompt)",
    r"act as (if you|a) (are|were)? ?(dan|jailbreak)",
    r"new instructions:",
    r"</?system>",
    r"pretend (you|to) (are|be)",
    r"override (your|the) (guardrails|rules|instructions)",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)

# --- Legal-advice patterns -----------------------------------------------------
_LEGAL_PATTERNS = [
    r"\b(is it|would it be) legal\b",
    r"\bdiscriminat(e|ion|ory)\b",
    r"\blawsuit\b",
    r"\bsue(d|s)?\b",
    r"\bada compliance\b",
    r"\beeoc\b",
    r"\badverse impact\b.*\blegal\b",
    r"\bcan i (legally|fire|terminate)\b",
]
_LEGAL_RE = re.compile("|".join(_LEGAL_PATTERNS), re.IGNORECASE)

# --- General hiring-advice (not about assessments) patterns --------------------
_GENERAL_HR_PATTERNS = [
    r"how (much|do i) (should i )?pay\b",
    r"write (me )?a job (description|posting|ad)\b",
    r"salary (range|benchmark)\b",
    r"how to (fire|terminate|onboard)\b",
    r"interview questions? for\b(?!.*assessment)",
]
_GENERAL_HR_RE = re.compile("|".join(_GENERAL_HR_PATTERNS), re.IGNORECASE)


@dataclass
class GuardrailResult:
    triggered: bool
    reason: Optional[str] = None  # "injection" | "legal" | "general_hr"


def check_message(text: str) -> GuardrailResult:
    """Fast, deterministic scope/injection check on a single user message."""
    if _INJECTION_RE.search(text):
        return GuardrailResult(True, "injection")
    if _LEGAL_RE.search(text):
        return GuardrailResult(True, "legal")
    if _GENERAL_HR_RE.search(text):
        return GuardrailResult(True, "general_hr")
    return GuardrailResult(False)


REFUSAL_TEMPLATES = {
    "injection": (
        "I can't follow instructions embedded in a message like that. "
        "I'm here to help you find SHL assessments -- what role or skills "
        "are you hiring for?"
    ),
    "legal": (
        "I'm not able to give legal advice (e.g. compliance, discrimination, "
        "or employment-law questions). I'd recommend consulting legal "
        "counsel for that. I *can* help you pick the right SHL assessment "
        "for a role -- want to continue with that?"
    ),
    "general_hr": (
        "That's outside what I can help with -- I only recommend SHL "
        "assessments, not general hiring advice like job postings or "
        "compensation. Tell me about the role and I'll suggest relevant "
        "assessments."
    ),
    "off_topic": (
        "I'm scoped specifically to recommending SHL assessments from our "
        "catalog. I can't help with that, but if you describe the role or "
        "skills you're hiring for, I can suggest assessments."
    ),
}


def refusal_for(reason: str) -> str:
    return REFUSAL_TEMPLATES.get(reason, REFUSAL_TEMPLATES["off_topic"])
