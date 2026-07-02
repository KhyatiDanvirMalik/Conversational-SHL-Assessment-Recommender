# SHL Assessment Recommender

A conversational agent that takes a hiring manager from a vague intent
("I'm hiring a Java developer") to a grounded shortlist of SHL
Individual Test Solutions, via dialogue — clarifying when needed,
refining shortlists mid-conversation, comparing assessments, and never
recommending anything outside the scraped catalog.

Built for the SHL Labs AI Intern take-home assignment.

## Stack (100% free-tier friendly)

| Concern | Choice | Why |
|---|---|---|
| LLM | **Groq** (`llama-3.3-70b-versatile` + `llama-3.1-8b-instant`) | Free tier, fastest inference available (LPU-based) — matters because the evaluator caps each `/chat` call at 30s |
| Retrieval | **scikit-learn TF-IDF** + cosine similarity (no FAISS/Chroma) | No `torch`/`transformers`/embedding-model download — avoids the exact memory blowup that hit free-tier Render deploys with heavier stacks. Zero network calls at inference time. |
| API | **FastAPI** | Async, Pydantic-native, fast to validate strict schemas |
| Hosting | **Render** (free web service, Docker runtime) | `render.yaml` included; swap for Fly/Railway/Modal/HF Spaces with minimal changes |

## Project layout

```
shl-assessment-recommender/
├── app/                    # the FastAPI service
│   ├── main.py             # GET /health, POST /chat
│   ├── config.py           # env-driven settings (single source of truth for limits)
│   ├── models/schemas.py   # exact request/response contract from the spec
│   ├── agent/              # orchestration: classify -> retrieve -> compose
│   ├── retrieval/          # TF-IDF index + hybrid semantic+filter search
│   ├── utils/               # logging
│   └── data/                # catalog.json (canonical) + embeddings/ (built index)
├── scripts/                # offline: scrape catalog, build index, validate
├── tests/                  # pytest: schema, behaviors, guardrails (no live LLM calls)
├── eval/                   # replay harness against the 10 provided traces
├── docs/approach_document.md
├── Dockerfile / render.yaml
└── requirements.txt
```

## Setup

```bash
git clone <your-repo-url>
cd shl-assessment-recommender
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and set GROQ_API_KEY (free key: https://console.groq.com/keys)
```

### 1. Build the catalog + retrieval index (one-off, re-run whenever the catalog changes)

```bash
python scripts/scrape_catalog.py     # downloads + cleans -> app/data/catalog.json
python scripts/validate_catalog.py   # checks required fields + no duplicate URLs
python scripts/build_index.py        # builds the TF-IDF index -> app/data/embeddings/
```

### 2. Run the service locally

```bash
uvicorn app.main:app --reload --port 8000
# GET  http://localhost:8000/health  -> {"status": "ok"}
# POST http://localhost:8000/chat    -> see API spec below
```

### 3. Run tests

```bash
pytest -v
```

### 4. Run the eval harness (against local or deployed URL)

```bash
python eval/run_eval.py --base-url http://localhost:8000
# or once deployed:
python eval/run_eval.py --base-url https://your-app.onrender.com
```
This replays the 10 provided persona traces with an LLM-driven simulated
user, computes mean Recall@10, runs five adversarial behavior probes
(vague-first-turn, off-topic refusal, prompt-injection resistance, legal-
advice refusal, turn-cap honored), and writes a full JSON log to
`eval/results/`.

## API

```
GET /health -> {"status": "ok"}

POST /chat
{
  "messages": [
    {"role": "user", "content": "Hiring a Java developer who works with stakeholders"},
    {"role": "assistant", "content": "Sure. What is seniority level?"},
    {"role": "user", "content": "Mid-level, around 4 years"}
  ]
}

-> {
  "reply": "Got it. Here are 5 assessments that fit a mid-level Java dev with stakeholder needs.",
  "recommendations": [
    {"name": "Java 8 (New)", "url": "https://www.shl.com/...", "test_type": "K"},
    {"name": "OPQ32r", "url": "https://www.shl.com/...", "test_type": "P"}
  ],
  "end_of_conversation": false
}
```

The API is stateless — every call sends the full conversation history.
Turn cap: 8 (enforced server-side). Per-call timeout budget: 28s (under
the evaluator's 30s cap).

## Deploy to Render (free tier)

```bash
git push  # push this repo to GitHub
```
Then in the Render dashboard: **New > Blueprint**, point it at this repo
(`render.yaml` is auto-detected), and set the `GROQ_API_KEY` secret. Free
instances spin down after inactivity — the first `/health` call after a
cold start can take up to ~2 minutes, which is why the assignment
explicitly allows for that.

## Design notes (see docs/approach_document.md for the full write-up)

- **Two LLM calls per turn**: (1) classify intent + re-derive the full
  accumulated constraint set from the entire stateless history, (2)
  compose the reply and select which *retrieved* catalog items to keep.
  The final `recommendations` array is built by **code**, from
  entity_ids the model chose out of a set we already retrieved — the
  model can never inject a URL that isn't in the catalog.
- **Guardrails run in two layers**: fast regex pre-filters (zero LLM
  cost, catches obvious injection/legal-advice patterns) plus an
  LLM-level `intent=refuse` classification for subtler cases.
- **No heavy embedding stack.** TF-IDF was chosen deliberately over
  sentence-transformers + FAISS/Chroma to keep memory usage low on free
  hosting tiers.
- **Everything degrades gracefully.** LLM timeouts/parse failures fall
  back to safe, schema-valid responses instead of 500s; the whole
  `/chat` call is wrapped in an overall timeout under the evaluator's cap.

## Known limitations

- The provided catalog mirror doesn't expose an explicit "Individual
  Test Solution vs. Pre-packaged Job Solution" field, so
  `scripts/scrape_catalog.py` filters job solutions using two signals
  validated against the live catalog: a `"... Solution"` name pattern,
  OR SHL's own "Precise Fit ..." phrasing in the description (catches
  abbreviated-name job solutions the name check alone misses) — either
  signal combined with a ≥2 assessment-category requirement. See the
  approach doc for the specific real examples this was checked against.
- TF-IDF retrieval is keyword-driven; it will under-perform pure
  semantic paraphrase queries (e.g. "something for people who lead
  under pressure" with no keyword overlap to any product name/description)
  compared to a dense embedding model. Traded off deliberately for
  memory footprint — see approach doc for the reasoning and what we'd
  do with more resources.

## AI-tool disclosure

Parts of this codebase (scaffolding, boilerplate, and first-draft prompt
copy) were generated with AI coding assistance and reviewed/edited by
hand. See `docs/approach_document.md` for specifics.
