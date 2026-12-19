# SBFLOW Pipeline

Multi-tenant document-intelligence backend: ingests technical documents and answers
questions about them with **inline citations and a grounding check on every answer**.

Built as the retrieval engine behind SBFLOW — a B2B RAG SaaS where each tenant
("copilot") owns an isolated document set and its own Qdrant collection.

**Stack** · Python 3.13 · FastAPI · Qdrant · Supabase (Postgres + Storage + JWT auth) · Claude · Cohere · MinerU

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full component and data-flow breakdown.

---

## Why this exists

Generic RAG falls over on real technical documents. Tables come out of the PDF
malformed, heading levels are flat so chunks lose their context, and the same
term means different things in two different manuals. This pipeline is the
set of fixes for those failures, measured rather than assumed.

Three retrieval failures found through the evaluation suite and fixed:

| Failure | Symptom | Fix |
| --- | --- | --- |
| Cross-document contamination | Answers merged facts from two unrelated manuals | Query-time document routing + per-copilot Qdrant collections |
| Duplicate-figure retrieval | The same figure caption returned N times, crowding out the answer | Content-hash dedup at chunk assembly |
| Homonym conflicts | One term, two meanings across documents | Contextual prefixes written into each chunk before embedding |

---

## Ingestion pipeline

`POST /ingest` → a 9-stage job, streamed to the client over Supabase Realtime.

| # | Stage | What it does |
| --- | --- | --- |
| 1 | Extract | MinerU (or LlamaParse) → text, layout, structure manifest |
| 2 | Summarize | Document-level summary + short description |
| 3 | Strategy | Claude classifies document family and picks a chunking strategy |
| 3.5 | Heading hierarchy | MinerU emits flat headings; Claude infers real levels and rebuilds `heading_path` |
| 3.6 | Table correction | Malformed tables are re-rendered as page images and re-read by Claude vision |
| 4 | Chunk plan | Strategy + structure → a plan, evaluated against gold sets before it runs |
| 5 | Upsert document | Record, relevance, content hash |
| 6 | Assemble chunks | Apply the plan, carry heading paths, dedup |
| 7 | Vision enrichment | Image and diagram descriptions |
| 8 | Contextual prefixes | Each chunk gets a document-aware prefix (contextual retrieval) |
| 9 | Store + embed | Dense + sparse vectors into Qdrant, chunks into Postgres |

Every run writes a trace to `run_traces/<job_id>/` — `document_structure.json`,
`strategy.json`, `chunk_plan.json` — which is what the chunk-plan evaluator scores.

## Query pipeline

`POST /query` and `POST /query/stream` → 10 steps, orchestrated in
[`services/retriever/query_pipeline.py`](services/retriever/query_pipeline.py).

```
1  Load conversation history
2  Reformulate        resolve pronouns, decompose multi-part questions
3  Route              pick the document(s), or return a picker
4  Hybrid search      dense (Cohere) + sparse (SPLADE), RRF fusion in Qdrant
5  Rerank             Cohere rerank over the fused candidates
6  Expand neighbors   pull adjacent chunks so answers aren't truncated mid-table
7  Assemble context   dedup, order, budget
8  Generate           streaming answer with inline citations
9  Verify grounding   Haiku checks every claim against its cited chunk — retry once on failure
10 Persist            save the assistant message, return
```

Step 9 is the part worth stealing: the answer is only returned if each factual
claim resolves to a chunk that was actually retrieved. An ungrounded answer is
regenerated once before the pipeline gives up and says so.

---

## Evaluation

Retrieval quality is a regression surface, so it is tested like one.

- **22 test suites · 162 tests · ~5,000 lines** under `tests/`, with
  `tests/retriever/` covering each pipeline step in isolation
- **Chunk-plan evaluator** (`evaluate_chunk_plans.py`) scores ingestion traces
  against gold sets in `evaluation/gold_sets/` — document family, chunk-split
  points, and must-keep-together blocks
- **Document-agent evaluator** (`evaluate_document_agents.py`) checks summary and
  strategy output, with the goal context overridable from the CLI

```bash
pytest -m "not integration"     # unit tests; integration tests hit paid APIs
python evaluate_chunk_plans.py run_traces --gold-set evaluation/gold_sets/sample.json
python evaluate_document_agents.py --priority quality
```

---

## Layout

```
api/routes/         ingest, query, copilots, conversations
services/           ingestion stages (extraction, chunking, vision, contextual…)
services/retriever/ the 10-step query pipeline, one module per step
models/             Pydantic contracts shared across both pipelines
evaluation/         gold sets and evaluator docs
migrations/         SQL migrations
tests/              22 suites
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
cp .env.example .env            # fill in credentials — see the table below
python scripts/setup.py         # installs deps, downloads embedding models
mineru-api --host 127.0.0.1 --port 8001 &   # extraction backend
uvicorn api.main:app --reload
```

Docker:

```bash
docker build -t sbflow-pipeline .
docker run --env-file .env -p 8000:8000 sbflow-pipeline
```

First-run setup:

1. Apply `supabase/jobs.sql` in the Supabase SQL editor
2. Add the `jobs` table to the `supabase_realtime` publication
3. `python -c "from utils.qdrant import ensure_documents_collection; ensure_documents_collection()"`

### Configuration

Put real values in `.env` — never in `.env.example`, which is tracked by git.

| Variable | Purpose |
| --- | --- |
| `SUPABASE_URL` / `SUPABASE_KEY` | Postgres, Storage, auth |
| `QDRANT_URL` / `QDRANT_KEY` | Vector store |
| `ANTHROPIC_KEY` or `OPENROUTER_API_KEY` | Generation, strategy, grounding (OpenRouter wins if both set) |
| `COHERE_KEY` | Dense embeddings + reranking |
| `MINERU_API_URL` | Extraction backend (default `http://127.0.0.1:8001`) |
| `EXTRACTION_PROVIDER` | `mineru` (default) or `llamaparse` |
| `RUN_TRACE_ENABLED` | Set `false` to skip per-run trace artifacts |

`HF_TOKEN` is read from your shell environment for model downloads. Export it in
your own profile — never commit it.

---

An OpenAPI spec is in [`openapi.yaml`](openapi.yaml); `streamlit_app.py` is a
local harness for exercising the pipeline without the frontend.
