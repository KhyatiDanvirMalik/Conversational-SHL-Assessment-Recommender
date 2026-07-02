"""
Pydantic models matching the assignment's API specification EXACTLY.

Any deviation here breaks the automated evaluator, per the spec:
"The schema is non-negotiable. Deviating breaks our automated evaluator,
and your submission will not score."
"""
from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, Field, field_validator


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: List[Message] = Field(default_factory=list)

    @field_validator("messages")
    @classmethod
    def not_empty(cls, v: List[Message]) -> List[Message]:
        if not v:
            raise ValueError("messages must contain at least one entry")
        return v


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str  # e.g. "K", "P", or "C, K" for multi-key assessments


class ChatResponse(BaseModel):
    reply: str
    # Spec: "recommendations are EMPTY when the agent is still gathering
    # context or refusing. It is an array of 1 to 10 items when the agent
    # has committed to a shortlist." We always emit [] (never null) so the
    # response is unambiguous for the automated grader.
    recommendations: List[Recommendation] = Field(default_factory=list)
    end_of_conversation: bool = False


class HealthResponse(BaseModel):
    status: str = "ok"
