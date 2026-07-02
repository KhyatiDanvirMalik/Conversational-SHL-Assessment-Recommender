"""
A simulated user, driven by an LLM, that mimics SHL's own replay harness:
given a persona (facts + an expected shortlist), it answers the agent's
questions truthfully from its facts, says "no preference" when asked
about something outside its facts, and signals it's done once the agent
delivers a shortlist it's happy with.

Personas are plain-text trace files under eval/traces/ (the 10 provided
markdown conversations, used here only to seed persona facts + expected
shortlists -- NOT replayed verbatim, since our agent's actual questions
may differ turn-by-turn from the original trace).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from groq import Groq

from app.config import get_settings

SIM_USER_SYSTEM_PROMPT = """You are role-playing as a hiring manager talking to an SHL assessment
recommendation chatbot. You have a fixed set of FACTS about the role you're hiring for.

Rules:
- Answer the chatbot's questions truthfully using ONLY the FACTS given.
- If asked about something not covered by your FACTS, say you have no
  particular preference and let the chatbot decide.
- Do not volunteer every fact at once unless asked broadly; respond
  naturally, like a real hiring manager in a short back-and-forth.
- Once the chatbot gives you a shortlist of assessments, respond with a
  short confirmation like "That works, thanks!" to end the conversation.
- Output ONLY the JSON object: {"message": "<your reply>", "done": true|false}
  where done=true once you've confirmed a shortlist and have nothing more to add.
"""


@dataclass
class Persona:
    name: str
    facts: str
    expected_shortlist: List[str] = field(default_factory=list)
    opening_message: str = ""


def load_persona_from_trace(trace_path: Path) -> Persona:
    """Parses one of the provided GenAI_SampleConversations/*.md traces
    into a Persona: the opening user line seeds the first message, and
    every catalog URL that appears anywhere in the trace becomes part of
    the expected shortlist for Recall@K scoring."""
    text = trace_path.read_text(encoding="utf-8")

    first_user_match = re.search(r"\*\*User\*\*\s*\n+>\s*(.+)", text)
    opening = first_user_match.group(1).strip() if first_user_match else "Hi, I need help finding an assessment."

    urls = sorted(set(re.findall(r"<(https://www\.shl\.com/[^>]+)>", text)))

    # Use the whole trace as loose "facts" context for the simulated user
    # to draw on when answering follow-up questions realistically.
    facts = text

    return Persona(
        name=trace_path.stem,
        facts=facts,
        expected_shortlist=urls,
        opening_message=opening,
    )


def load_all_personas(traces_dir: Path) -> List[Persona]:
    return [load_persona_from_trace(p) for p in sorted(traces_dir.glob("*.md"))]


class SimulatedUser:
    def __init__(self, persona: Persona):
        self.persona = persona
        settings = get_settings()
        self.client = Groq(api_key=settings.groq_api_key)
        self.model = settings.groq_model_fast

    def respond(self, conversation_so_far: str, latest_agent_message: str) -> tuple[str, bool]:
        user_prompt = (
            f"FACTS (a real conversation transcript from a similar persona -- draw on the "
            f"role/context/details in it, don't repeat it verbatim):\n{self.persona.facts[:3000]}\n\n"
            f"CONVERSATION SO FAR:\n{conversation_so_far}\n\n"
            f"AGENT'S LATEST MESSAGE:\n{latest_agent_message}\n\n"
            "Produce the JSON described in the system prompt now."
        )
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SIM_USER_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.4,
            max_tokens=300,
            response_format={"type": "json_object"},
        )
        raw = completion.choices[0].message.content or "{}"
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return "That works, thanks!", True
        return data.get("message", "That works, thanks!"), bool(data.get("done", False))
