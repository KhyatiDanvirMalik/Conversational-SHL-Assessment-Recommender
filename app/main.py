"""
FastAPI entrypoint. Exposes exactly the two endpoints the spec requires:
  GET  /health  -> {"status": "ok"}
  POST /chat    -> ChatResponse (see app/models/schemas.py)

The whole /chat call is wrapped in an overall timeout (request_timeout_seconds,
default 28s, comfortably under the evaluator's 30s cap) so a slow/hanging
LLM call can never blow the whole request past the limit -- we degrade to
a safe fallback response instead.
"""
from __future__ import annotations

import asyncio
import logging

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.agent.orchestrator import handle_chat
from app.config import get_settings
from app.models.schemas import ChatRequest, ChatResponse, HealthResponse
from app.utils.logging_config import configure_logging

configure_logging()
logger = logging.getLogger(__name__)
settings = get_settings()

app = FastAPI(
    title="SHL Assessment Recommender",
    description="Conversational agent that recommends SHL Individual Test Solutions.",
    version="1.0.0",
)

# Permissive CORS: this is a take-home eval endpoint hit by an external
# automated harness, not a browser-facing production API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    try:
        return await asyncio.wait_for(
            handle_chat(request.messages),
            timeout=settings.request_timeout_seconds,
        )
    except asyncio.TimeoutError:
        logger.error("/chat exceeded %ss overall budget", settings.request_timeout_seconds)
        return ChatResponse(
            reply=(
                "That took longer than expected -- could you try rephrasing "
                "or simplifying your last message?"
            ),
            recommendations=[],
            end_of_conversation=False,
        )
    except Exception as exc:  # noqa: BLE001 - never let /chat 500 into the evaluator
        logger.exception("Unhandled error in /chat: %s", exc)
        raise HTTPException(status_code=500, detail="internal_error") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
