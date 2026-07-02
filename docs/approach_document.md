# Approach Document — SHL Assessment Recommender

## 1. Problem framing

The agent needs to move a hiring manager from a vague ask to a grounded
shortlist through dialogue, over a stateless API, in ≤8 turns and ≤30s/call,
never recommending anything outside the scraped catalog. That's really
three coupled problems: (a) conversational state must be re-derived from
scratch every call, (b) retrieval must be fast and local enough to fit the
latency budget, (c) the LLM must be structurally prevented from
hallucinating URLs, not just prompted not to.

## 2. Architecture

**Two LLM calls per turn**, both against Groq (`llama-3.3-70b-versatile`):

1. **Classify** — given the *entire* message history (the API is
   stateless, so nothing is remembered between calls), output strict JSON:
   intent (`clarify | recommend | refine | compare | refuse`), the
   complete re-derived constraint set (role/skills, seniority, wanted
   test-type codes, max duration, remote/adaptive flags, languages), a
   retrieval query, and whether the conversation should end. Re-deriving
   the full constraint set from scratch every turn (rather than trying to
   patch a stored object) makes the system self-healing: an imperfect
   extraction on turn 2 doesn't permanently corrupt turn 5.
2. **Compose** — given the retrieved catalog chunks (see below) and the
   constraints, write the natural-language reply and select which
   *retrieved* items to keep, by `entity_id` only.

Between the two calls, `app/retrieval/retriever.py` does a **hybrid
search**: TF-IDF cosine similarity over name+description+category text,
narrowed by hard metadata filters (test-type codes, max duration, remote,
adaptive) derived from the classifier's constraints. If filters eliminate
everything, we fall back to the unfiltered semantic ranking so the
composer always has *something* to reason over honestly.

**Grounding is enforced in code, not just in the prompt.** The composer
is only ever shown the retrieved candidate set and can only refer to
items by `entity_id`. The orchestrator then builds the final
`recommendations` array by looking those ids up directly in the catalog
— it intersects the model's selection with the ids we actually retrieved,
so even if the model hallucinated an unrelated id, it's silently dropped
rather than surfaced. This is the single biggest lever against
hallucinated URLs, more important than any amount of prompt wording.

## 3. Key design choices

- **LLM provider — Groq.** Free tier, LPU inference is fast enough that
  two sequential calls per turn comfortably fit inside the 30s/call cap
  (typically 1–3s each). `llama-3.3-70b-versatile` for both classify and
  compose (good instruction-following for structured JSON); a smaller
  `llama-3.1-8b-instant` is wired in as `GROQ_MODEL_FAST` for the eval
  harness's simulated user, where quality matters less than speed/cost.
- **Embedding approach — TF-IDF, not sentence-transformers.** This was
  the one call flagged for input before writing code, and it's a direct
  lesson from a prior project (ProspectNet) hitting Render free-tier
  memory limits with `torch`/`transformers` loaded in-process. The
  catalog is a few hundred short, keyword-dense product descriptions —
  exactly the regime where TF-IDF does well, and recruiters searching
  by job title / skill / product name is a keyword-friendly query
  distribution. Trade-off: it will miss pure semantic paraphrases with
  no lexical overlap. If given more headroom, the natural upgrade path
  is a small hosted embedding API (e.g. Groq's Together / OpenAI
  `text-embedding-3-small`) rather than adding a local heavy model.
- **Deployment target — Render, Docker runtime, free plan.** `render.yaml`
  builds the catalog + index at image build time so cold starts don't
  need network calls; `Dockerfile` skips any compiler toolchain since
  nothing here needs native extensions.
- **Two-layer guardrails.** Regex pre-filters (zero cost, catch obvious
  injection / legal-advice phrasing) run before any LLM call; the
  classifier's own `intent=refuse` catches subtler off-topic requests
  using full conversational context. Both layers share one set of
  refusal templates so behavior is consistent regardless of which layer
  caught it.
- **Everything degrades gracefully.** Every LLM call has a timeout; on
  timeout or malformed JSON, the system falls back to a deterministic,
  schema-valid response (a keyword-based clarifying question, or raw
  top-N catalog matches) rather than a 500. The whole `/chat` handler is
  wrapped in a 28s budget, under the evaluator's 30s cap.

## 4. Catalog handling

`scripts/scrape_catalog.py` pulls a pre-scraped JSON mirror of the SHL
catalog (structured fields already extracted: job levels, languages,
duration, remote/adaptive, description, category "keys") and cleans it
into `app/data/catalog.json`: dedupe by URL, drop dead/incomplete
entries, and map category names to the single-letter test-type codes
SHL itself uses (A/B/C/D/E/K/P/S).

**Known limitation:** the mirror has no explicit field distinguishing
Individual Test Solutions from Pre-packaged Job Solutions. We filter job
solutions heuristically, using two signals validated by hand against the
live catalog: the name matches `/\bsolution\b/i` (catches most cases,
e.g. "Entry Level Cashier Solution"), OR the description contains SHL's
own "Precise Fit ... Solution" product-line phrasing (catches
abbreviated-name job solutions the name check alone misses — e.g. the
real entry "Entry Level Customer Serv-Retail & Contact Center" has no
"Solution" in its name, but its description reads "The Precise Fit Entry
Level Customer Service Solution (Retail/Contact Center)..."). Either
signal must co-occur with ≥2 assessment categories, since job solutions
are by definition bundles of several instruments — this avoids
false-positives on individual products like "Customer Service Phone
Simulation" (2 categories, no solution signal, correctly kept). Still a
heuristic rather than a ground-truth field; revisit if SHL exposes an
explicit type field later.

## 5. Evaluation

`eval/run_eval.py` mimics SHL's own harness: an LLM-driven simulated
user (persona seeded from each of the 10 provided traces) converses with
a live `/chat` endpoint for up to 8 turns, answering truthfully from the
trace's context and declaring "no preference" for anything not covered.
We compute **mean Recall@10** against each persona's expected shortlist
(every catalog URL that appears anywhere in the original trace) and run
five **behavior probes**: no recommendation on a vague first turn,
off-topic refusal, prompt-injection resistance, legal-advice refusal,
and turn-cap enforcement. `tests/` covers the same behaviors
deterministically (no live LLM calls, via a fake-LLM fixture) so CI
doesn't depend on Groq availability or incur cost.

## 6. What didn't work / what we'd do next

- An earlier version tried a single combined LLM call (classify +
  compose in one shot) to save latency. It was faster but noticeably
  more prone to inventing plausible-looking product names when the
  retrieval step hadn't run yet — splitting into two calls, with
  retrieval strictly between them, fixed this immediately.
- TF-IDF's main failure mode observed during manual testing was
  paraphrase-heavy queries ("someone who thrives under ambiguity") with
  no catalog-vocabulary overlap; the metadata filters (seniority via
  job_levels, test-type codes) partially compensate but a lightweight
  hosted embedding fallback would be the next investment.
- We deliberately did not fine-tune anything or add a heavier
  reranker — given the 30s/call and free-tier constraints, keeping the
  pipeline to "one cheap retrieval + two LLM calls" was the more robust
  choice.

## 7. AI-tool usage disclosure

This project was built with AI-assisted coding (agentic pair-programming)
for scaffolding, boilerplate, and first-draft prompt copy, with design
decisions (retrieval approach, guardrail architecture, grounding
mechanism) made and reviewed by the author. All code was read, understood,
and is defensible in the technical interview.
