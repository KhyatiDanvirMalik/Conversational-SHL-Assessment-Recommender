"""
Shared fixtures.

Tests never call the real Groq API (no network, no cost, deterministic).
Instead we monkeypatch app.agent.llm_client.call_llm_json with a fake that
returns canned JSON per test, and build a tiny in-memory catalog + TF-IDF
index in a temp directory so retrieval tests don't depend on the real
scraped catalog being present.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.retrieval.indexer import build_index  # noqa: E402
from app.retrieval import vector_store as vs_module  # noqa: E402

FAKE_CATALOG: List[Dict[str, Any]] = [
    {
        "entity_id": "1001",
        "name": "Java 8 (New)",
        "link": "https://www.shl.com/products/product-catalog/view/java-8-new/",
        "description": "Multi-choice test that measures core Java 8 language features.",
        "keys": ["Knowledge & Skills"],
        "test_type": "K",
        "job_levels": ["Mid-Professional"],
        "languages": ["English (USA)"],
        "duration": "15 minutes",
        "remote": "yes",
        "adaptive": "no",
    },
    {
        "entity_id": "1002",
        "name": "Occupational Personality Questionnaire OPQ32r",
        "link": "https://www.shl.com/products/product-catalog/view/occupational-personality-questionnaire-opq32r/",
        "description": "Measures 32 workplace behaviour dimensions relevant to performance.",
        "keys": ["Personality & Behavior"],
        "test_type": "P",
        "job_levels": ["Manager", "Director", "Executive"],
        "languages": ["English International"],
        "duration": "25 minutes",
        "remote": "yes",
        "adaptive": "no",
    },
    {
        "entity_id": "1003",
        "name": "Global Skills Assessment",
        "link": "https://www.shl.com/products/product-catalog/view/global-skills-assessment/",
        "description": "Self-reported behaviors measure across the Great 8 Domains.",
        "keys": ["Competencies", "Knowledge & Skills"],
        "test_type": "C, K",
        "job_levels": ["General Population"],
        "languages": ["English (USA)"],
        "duration": "16 minutes",
        "remote": "yes",
        "adaptive": "no",
    },
]


@pytest.fixture()
def fake_catalog_index(tmp_path, monkeypatch):
    catalog_path = tmp_path / "catalog.json"
    index_dir = tmp_path / "embeddings"
    index_dir.mkdir()

    with open(catalog_path, "w", encoding="utf-8") as f:
        json.dump(FAKE_CATALOG, f)

    build_index(catalog_path=catalog_path, index_dir=index_dir)

    # force the module-level singleton to reload from our temp index
    vs_module._store = vs_module.VectorStore(index_dir=index_dir)
    yield index_dir
    vs_module._store = None


@pytest.fixture()
def fake_llm(monkeypatch):
    """Usage: fake_llm.set_response({...}) then call the code under test."""

    class _FakeLLM:
        def __init__(self):
            self.responses: List[Dict[str, Any]] = []
            self.calls: List[Dict[str, str]] = []

        def set_responses(self, *responses: Dict[str, Any]):
            self.responses = list(responses)

        async def __call__(self, system_prompt: str, user_prompt: str, **kwargs):
            self.calls.append({"system": system_prompt, "user": user_prompt})
            if not self.responses:
                raise RuntimeError("fake_llm: no more canned responses queued")
            return self.responses.pop(0)

    fake = _FakeLLM()
    monkeypatch.setattr("app.agent.intent_classifier.call_llm_json", fake)
    monkeypatch.setattr("app.agent.orchestrator.call_llm_json", fake)
    return fake
