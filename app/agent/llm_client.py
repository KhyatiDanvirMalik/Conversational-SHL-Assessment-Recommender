"""
Thin wrapper over the Groq API (OpenAI-compatible /chat/completions).

Why Groq: free tier, extremely fast inference (LPU-based), which matters
because the evaluator caps each POST /chat call at 30 seconds and the
orchestrator makes up to two LLM calls per turn. Swap-friendly: if you
want to point this at OpenAI/Anthropic/OpenRouter instead, only this
file needs to change (same call signature).
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Dict, Optional

from groq import Groq
from tenacity import retry, stop_after_attempt, wait_fixed, retry_if_exception_type

from app.config import get_settings

logger = logging.getLogger(__name__)

_settings = get_settings()
_client: Optional[Groq] = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        if not _settings.groq_api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        _client = Groq(api_key=_settings.groq_api_key)
    return _client


class LLMError(Exception):
    pass


class LLMTimeoutError(LLMError):
    pass


@retry(
    stop=stop_after_attempt(2),
    wait=wait_fixed(1),
    retry=retry_if_exception_type(LLMError),
    reraise=True,
)
def _call_groq_sync(system_prompt: str, user_prompt: str, model: str, json_mode: bool) -> str:
    client = _get_client()
    try:
        kwargs: Dict[str, Any] = dict(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=1200,
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        completion = client.chat.completions.create(**kwargs)
        return completion.choices[0].message.content or ""
    except Exception as exc:  # noqa: BLE001 - normalize all provider errors
        logger.warning("Groq call failed: %s", exc)
        raise LLMError(str(exc)) from exc


async def call_llm_json(
    system_prompt: str,
    user_prompt: str,
    model: Optional[str] = None,
    timeout_seconds: Optional[int] = None,
) -> Dict[str, Any]:
    """Call the LLM expecting a strict JSON object back. Raises LLMTimeoutError
    or LLMError on failure so the orchestrator can apply its fallback path."""
    model = model or _settings.groq_model
    timeout_seconds = timeout_seconds or _settings.llm_timeout_seconds

    loop = asyncio.get_event_loop()
    try:
        raw = await asyncio.wait_for(
            loop.run_in_executor(None, _call_groq_sync, system_prompt, user_prompt, model, True),
            timeout=timeout_seconds,
        )
    except asyncio.TimeoutError as exc:
        raise LLMTimeoutError(f"LLM call exceeded {timeout_seconds}s") from exc

    raw = raw.strip()
    # Defensive: strip accidental code fences even though we requested JSON mode.
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:]
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.warning("Failed to parse LLM JSON output: %s | raw=%s", exc, raw[:500])
        raise LLMError(f"Invalid JSON from LLM: {exc}") from exc
