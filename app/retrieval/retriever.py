"""
Hybrid retriever: TF-IDF semantic search + hard metadata filters
(test_type, max duration, remote, adaptive).

This is what stops the LLM from hallucinating: the composer LLM call
(agent/prompts.py::COMPOSE_SYSTEM_PROMPT) is only ever shown items that
came out of `retrieve()`, and the orchestrator only builds the final
`recommendations` array from entity_ids the LLM chose OUT OF THAT SET.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.retrieval.vector_store import get_vector_store


def _parse_duration_minutes(duration_str: str) -> Optional[int]:
    if not duration_str:
        return None
    digits = "".join(ch for ch in duration_str if ch.isdigit())
    return int(digits) if digits else None


def _passes_filters(entry: Dict[str, Any], constraints: Dict[str, Any]) -> bool:
    test_types_wanted = constraints.get("test_types_wanted") or []
    if test_types_wanted:
        entry_types = set(entry.get("test_type", "").replace(" ", "").split(","))
        if not entry_types.intersection(set(test_types_wanted)):
            return False

    max_duration = constraints.get("max_duration_minutes")
    if max_duration:
        entry_minutes = _parse_duration_minutes(entry.get("duration", ""))
        if entry_minutes is not None and entry_minutes > max_duration:
            return False

    remote_required = constraints.get("remote_required")
    if remote_required is True and str(entry.get("remote", "")).lower() != "yes":
        return False

    adaptive_required = constraints.get("adaptive_required")
    if adaptive_required is True and str(entry.get("adaptive", "")).lower() != "yes":
        return False

    return True


def retrieve(
    query: str,
    constraints: Optional[Dict[str, Any]] = None,
    top_k: int = 10,
    candidate_pool: int = 40,
    extra_queries: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Returns up to `top_k` catalog entries most relevant to `query`, after
    applying hard metadata filters derived from `constraints`. If filters
    eliminate everything, we fall back to the unfiltered semantic ranking
    so the agent always has *something* grounded to reason over (it can
    still decide to recommend 0 items if truly nothing fits).

    `extra_queries`: additional facet queries run as SEPARATE TF-IDF
    searches and merged in by INTERLEAVED RANK, not raw score. This
    matters because a single blended query string (e.g. "Java developer
    mid-level stakeholders communication") is a bag of words dominated by
    whichever term cluster has the strongest keyword overlap in the
    corpus. In this catalog, "Java"/"developer" match dozens of
    Knowledge & Skills items very strongly, while "stakeholders" barely
    overlaps any single item's vocabulary -- so a plain top-N sort on one
    blended query (or even on raw cosine score across multiple queries)
    silently buries every Personality/Behavior-type result outside the
    candidate pool entirely, even though it's clearly relevant. Merging
    each facet's results by their OWN rank (this facet's #1 result, then
    each facet's #2, ...) guarantees every facet gets representation
    regardless of how its absolute similarity scores compare to another
    facet's.
    """
    constraints = constraints or {}
    store = get_vector_store()

    queries = [query] if query and query.strip() else []
    for q in extra_queries or []:
        q = (q or "").strip()
        if q and q.lower() not in (existing.lower() for existing in queries):
            queries.append(q)
    if not queries:
        queries = [""]

    per_query_ranked = [store.search(q, top_k=candidate_pool) for q in queries]

    merged: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    max_len = max((len(r) for r in per_query_ranked), default=0)
    for i in range(max_len):
        for ranked in per_query_ranked:
            if i < len(ranked):
                entry, _score = ranked[i]
                eid = str(entry.get("entity_id"))
                if eid not in merged:
                    merged[eid] = entry
                    order.append(eid)

    ordered_entries = [merged[eid] for eid in order]
    filtered = [e for e in ordered_entries if _passes_filters(e, constraints)]
    if filtered:
        return filtered[:top_k]

    # Fallback: no filtered matches, return best semantic matches anyway
    # (composer LLM will honestly say if none truly fit).
    return ordered_entries[:top_k]


def get_by_entity_ids(entity_ids: List[str]) -> List[Dict[str, Any]]:
    """Look up full catalog entries by entity_id, preserving input order."""
    store = get_vector_store()
    store.ensure_loaded()
    by_id = {str(e.get("entity_id")): e for e in store.metadata}
    return [by_id[eid] for eid in entity_ids if eid in by_id]
