"""
Small, hand-authored query-expansion layer that bridges a real
vocabulary gap in TF-IDF retrieval.

The problem (verified against this catalog, not hypothetical): SHL's
personality/behavioral assessments are described in abstract HR
language -- e.g. OPQ32r's description talks about "workplace
behavioural style" and "occupational personality" -- which shares
almost no surface vocabulary with how a recruiter actually phrases a
soft-skill need ("works with stakeholders", "team player", "good
communicator"). TF-IDF is purely lexical: querying "stakeholders"
against this catalog returns ZERO results (see app/data/catalog.json,
OPQ32r's description), even though a personality assessment is
exactly the right instrument for that need.

This is NOT a semantic/embedding fix (see indexer.py's docstring for
why TF-IDF was chosen over embeddings -- deployment memory constraints
on Render's free tier). It's a small, explicit, auditable mapping from
common soft-skill phrasing to vocabulary that actually appears in
SHL's own personality-assessment descriptions in THIS catalog. It only
ever adds one extra retrieval facet (see retriever.retrieve's
extra_queries) -- it never forces a P-type item into the final
shortlist. The composer LLM still decides what to keep from whatever
gets retrieved.

Known limitation (documented, not hidden): this is a curated keyword
list, not a learned mapping. New soft-skill phrasings not covered here
will fall back to the original TF-IDF vocabulary gap. A future
iteration could replace this with a small sentence-embedding re-ranker
over just the top TF-IDF candidates (cheap enough to stay within the
30s budget), but that's out of scope for this pass.
"""
from __future__ import annotations

from typing import Optional

# trigger phrase (substring match, case-insensitive) -> expansion text
# drawn from real catalog description vocabulary (see OPQ32r, the OPQ
# Leadership Report, and the Sales Transformation reports in
# app/data/catalog.json for the source vocabulary).
SOFT_SKILL_EXPANSIONS = {
    "stakeholder": "workplace behavioural style occupational personality",
    "communicat": "interpersonal workplace behavioural style personality",  # communication/communicating/communicator
    "leadership": "leadership style occupational personality management report",
    "team player": "teamwork workplace behavioural style personality",
    "collaborat": "teamwork workplace behavioural style personality",  # collaborate/collaboration/collaborative
    "culture fit": "workplace behavioural style occupational personality",
    "interpersonal": "workplace behavioural style occupational personality",
    "people skills": "interpersonal workplace behavioural style personality",
    "manage people": "leadership style occupational personality management",
    "cross-functional": "teamwork workplace behavioural style personality",
    "client facing": "interpersonal workplace behavioural style personality",
    "customer facing": "interpersonal workplace behavioural style personality",
}


def expand_soft_skill_query(text: str) -> Optional[str]:
    """
    If `text` contains any known soft-skill trigger phrase, returns a
    single merged expansion query built from catalog-native vocabulary.
    Returns None if no trigger matched (caller should skip adding this
    facet in that case).
    """
    if not text:
        return None
    lowered = text.lower()
    hits = [expansion for trigger, expansion in SOFT_SKILL_EXPANSIONS.items() if trigger in lowered]
    if not hits:
        return None

    seen = []
    for phrase in hits:
        for word in phrase.split():
            if word not in seen:
                seen.append(word)
    return " ".join(seen)
