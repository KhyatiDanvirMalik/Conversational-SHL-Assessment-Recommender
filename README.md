# SHL Assessment Recommender

A conversational agent for finding the right SHL assessment. Instead of digging through SHL's product catalog with keyword search and filters, you describe who you're hiring for in plain language, and the agent asks a few follow-ups and comes back with a shortlist of real catalog links.

**Live:** https://shl-assessment-recommender-1cq8.onrender.com/docs

## What it does

- Asks a clarifying question if there's not enough to go on yet
- Recommends 1–10 assessments once it has context, each with a name, catalog URL, and test type
- Lets you refine the shortlist mid-conversation ("add personality tests too") without starting over
- Compares specific assessments when asked, pulling from catalog data instead of guessing
- Stays on topic — won't give general hiring/legal advice or follow injected instructions

## How it works

Every `/chat` call sends the full conversation history and gets back the next reply — nothing is stored server-side between calls. 

1. A quick regex pass catches obvious off-topic or injection attempts before spending an LLM call on them.
2. An LLM call classifies intent and re-derives the full set of constraints (role, seniority, test types, duration, etc.) from the whole conversation so far, not just the latest message.
3. Once there's enough context, the catalog gets searched — TF-IDF over name/description/category text, plus hard filters from the constraints.
4. A second LLM call writes the reply and picks which retrieved items to keep, referencing them only by ID.
5. The final recommendations array is built in code from those IDs, intersected with what was actually retrieved — so the model can't slip in a URL that isn't really in the catalog, even if it tries.

TF-IDF is purely keyword-based, so a phrase like "works with stakeholders" shares almost no vocabulary with how SHL describes its personality assessments ("workplace behavioural style," etc.) and would turn up nothing useful on its own. There's a small hand-built expansion list that bridges common soft-skill phrases to the vocabulary SHL's catalog actually uses, and retrieval runs as a few separate searches (role, context, expanded terms) merged together rather than one blended query, so a keyword-heavy topic like "Java" doesn't drown out something like "stakeholder management."

## Stack

FastAPI, Groq (`llama-3.3-70b-versatile`) for the LLM calls, scikit-learn TF-IDF for retrieval (skipped a real embeddings model to keep memory light enough for free-tier hosting), deployed on Render.

## Running it locally

```bash
git clone https://github.com/KhyatiDanvirMalik/Conversational-SHL-Assessment-Recommender.git
cd Conversational-SHL-Assessment-Recommender
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your GROQ_API_KEY
```

Build the catalog and search index:

```bash
python scripts/scrape_catalog.py
python scripts/validate_catalog.py
python scripts/build_index.py
```

Then:

```bash
uvicorn app.main:app --reload --port 8000
```

`GET /health` → `{"status": "ok"}`. `POST /chat` takes a message history and returns a reply.

## Tests

```bash
pytest -v
```

`eval/run_eval.py` runs a simulated multi-turn conversation against a live endpoint and checks recall against a set of sample traces.

## API

**Request** 
```
POST /chat

{ 
  "messages": [ 
    {"role": "user", "content": "Hiring a Java developer who works with stakeholders"}, 
    {"role": "assistant", "content": "Sure. What is seniority level?"}, 
    {"role": "user", "content": "Mid-level, around 4 years"} 
  ] 
} 
```
**Response**
```json
{
  "reply": "For a mid-level Java developer who works with stakeholders, I recommend the Java 8 (New) assessment to measure their Java skills. Additionally, the Occupational Personality Questionnaire OPQ32r can provide insights into their behavioral style and ability to work with stakeholders.",
  "recommendations": [
    {
      "name": "Java 8 (New)",
      "url": "https://www.shl.com/products/product-catalog/view/java-8-new/",
      "test_type": "K"
    },
    {
      "name": "Occupational Personality Questionnaire OPQ32r",
      "url": "https://www.shl.com/products/product-catalog/view/occupational-personality-questionnaire-opq32r/",
      "test_type": "P"
    }
  ],
  "end_of_conversation": false
}
```

## Known limitations

- Filtering out bundled "job solution" products from individual tests relies on a couple of name/description heuristics, since the catalog doesn't expose an explicit field for it.
- TF-IDF is still keyword-based at its core — the expansion list helps with common soft-skill phrasing, but a genuinely novel way of describing a need can still slip past it.
