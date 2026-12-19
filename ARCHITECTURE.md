# Architecture

SBFLOW Pipeline ("Intel Copilot API") is a FastAPI service with two main flows:

1. **Ingestion**: a user uploads a document. It is parsed, chunked, enriched, embedded and indexed in Qdrant under a *copilot*.
2. **Retrieval (RAG)**: a user asks a question in a conversation. The query is reformulated, routed, searched with hybrid search, reranked, answered with citations, and checked for grounding.

## High-level view

```
                ┌──────────────┐        ┌─────────────────────┐
 Client / UI ──▶│  FastAPI     │──────▶ │ Supabase Auth (JWT) │
 (frontend,     │  api/main.py │        └─────────────────────┘
  streamlit)    └──────┬───────┘
                       │
        ┌──────────────┼──────────────────────────┐
        ▼              ▼                          ▼
  /ingest, /job   /copilots, /chunks     /conversations, /query
        │                                         │
        ▼                                         ▼
 services/jobs.py                      services/retriever/query_pipeline.py
 (ingestion pipeline,                  (retrieval pipeline)
  FastAPI BackgroundTask)                         │
        │                                         │
        ▼                                         ▼
 ┌─────────────────────────── External services ───────────────────────────┐
 │ Supabase Storage (raw files)   Supabase Postgres (jobs, documents,      │
 │ MinerU / LlamaParse / PyMuPDF  chunks, copilots, conversations,         │
 │ Claude (Anthropic/OpenRouter)  messages, profiles) + Realtime           │
 │ Cohere (embed v4, rerank 3.5)  Qdrant (one collection per copilot:      │
 │ SPLADE sparse model (local)    `copilot_<id>`, dense + sparse vectors)  │
 └─────────────────────────────────────────────────────────────────────────┘
```

## Directory layout

| Path | Role |
|------|------|
| `api/main.py` | FastAPI app, CORS, lifespan (pre-loads the SPLADE sparse model), `/health` |
| `api/routes/` | HTTP routes: `jobs`, `copilots`, `conversations`, `query` |
| `services/` | Ingestion business logic (one module per pipeline step) |
| `services/retriever/` | Retrieval/RAG pipeline (one module per step) |
| `models/` | Pydantic models (jobs, documents, chunking, extraction, retrieval, conversations, goals, auth) |
| `utils/` | Settings (`config.py`), Supabase/Qdrant clients, JWT auth, LLM cost tracking |
| `agents/` | Reserved for future agent workflows (empty) |
| `supabase/`, `migrations/` | SQL for tables, storage, and schema changes |
| `tests/` | Pytest suite (`tests/retriever/` covers the RAG steps) |
| `evaluation/`, `evaluate_*.py` | Offline evaluation of chunk plans and document agents |
| `streamlit_app.py` | Small Streamlit test UI that calls the API |
| `scripts/setup.py` | Installs dependencies and downloads ML models |
| `Dockerfile`, `Docker-compose.prod.yml` | Container build and production deployment |
| `openapi.yaml` | API contract |

## API surface

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/ingest` | Upload a file with goal context and an optional `copilot_id`. Creates a job and starts background processing |
| GET | `/job/{job_id}/progress` | SSE stream of job progress, fed by Supabase Realtime on the `jobs` table |
| POST/GET | `/copilots` | Create or list the copilots of the caller's client |
| GET | `/copilots/{id}/documents` | List a copilot's documents |
| GET | `/chunks/{chunk_id}` | Chunk detail, used for citations |
| GET/POST | `/conversations` | List or create conversations |
| GET | `/conversations/{id}/messages` | Message history |
| POST | `/query` | Ask a question and get the full answer |
| POST | `/query/stream` | Ask a question and get a streamed answer |
| GET | `/health` | Liveness check |

**Auth** (`utils/auth.py`): every request carries a Supabase JWT, which is verified against the JWKS. The user's `client_id` comes from `profiles`. `verify_copilot_access` checks that a copilot belongs to that client, which makes the service multi-tenant per client and per copilot.

## Ingestion pipeline (`services/jobs.py::process_job`)

`/ingest` computes a SHA-256 content hash to detect duplicates, assigns a unique display name, uploads the raw file to Supabase Storage, inserts a `jobs` row, and then runs `process_job` as a background task. Progress and warnings are written to the `jobs` row as the pipeline runs.

| Step | Module | What it does |
|------|--------|--------------|
| 1. Extract | `detection.py`, `extraction.py`, `mineru.py`, `quality.py` | Detects the format (PDF, DOCX, PPTX, image, URL) and extracts pages, images and a *structure manifest*. MinerU is the default; LlamaParse, PyMuPDF and python-docx are fallbacks. It then scores extraction quality |
| 2. Summarize | `claude.py` | Writes a document summary and a short description with Claude |
| 3. Strategy | `claude.py`, `goals.py` | Claude analyzes the document against the user's goal (role, use case, priority) and returns the document family, chunk driver, target/max chunk tokens, language and relevance score |
| 3.5 Hierarchy | `hierarchy.py` | Claude reclassifies MinerU's flat headings into a real hierarchy and rebuilds `heading_path` |
| 3.6 Tables | `table_correction.py` | Finds malformed tables, renders their pages, and has Claude vision rewrite them as markdown (best effort) |
| 4. Chunk plan | `chunking.py` | Builds a structure-aware chunk plan from the strategy |
| 5. Document record | `documents.py` | Upserts the `documents` row with metadata, strategy and relevance decision |
| 6. Assemble | `chunking.py` | Materializes chunks from the plan |
| 7. Vision | `vision.py` | Adds image descriptions to chunks that contain images |
| 8. Context | `contextual.py` | Generates a contextual-retrieval prefix for each chunk |
| 9. Store and embed | `documents.py`, `embedding.py` | Saves chunks to Postgres `chunks`. Computes Cohere `embed-v4.0` dense vectors (1024-d) and SPLADE sparse vectors and upserts them into Qdrant `copilot_<id>` |
| Eval loop (optional) | `evaluation.py`, `diagnosis.py` | Generates test questions and measures retrieval quality. Below the threshold, Claude diagnoses the problem, the strategy is adjusted, and the document is re-chunked, re-embedded and re-evaluated, up to `eval_max_attempts` times |

At the end the job is marked complete, LLM costs are recorded (`utils/costs.py`), and a run trace is written to `run_traces/<job_id>/` (`traces.py`).

## Retrieval pipeline (`services/retriever/query_pipeline.py::process_query`)

| Step | Module | What it does |
|------|--------|--------------|
| 0. History | `conversations.py` | Saves the user message and loads conversation history |
| 1. Reformulate | `reformulation.py` | Haiku rewrites the query into a self-contained query, splits multi-part questions into sub-queries, or asks for clarification. It also classifies intent |
| 2. Route | `routing.py` | Picks which documents in the copilot to search, or returns a document picker to the user |
| 3. Search | `search.py` | Hybrid Qdrant search with Cohere dense and SPLADE sparse vectors, combined with prefetch and RRF fusion. Sub-queries run concurrently |
| 4. Rerank | `reranking.py` | Cohere `rerank-v3.5` plus an intent-aware boost. Keeps the top 7 per (sub-)query |
| 5. Expand | `expansion.py` | For procedural and troubleshooting intents, also pulls the neighbouring chunks (index ± 1) |
| 6. Assemble | `assembly.py` | Builds the prompt context with numbered sources. No LLM call |
| 7. Generate | `generation.py` | Sonnet writes the answer with inline `[N]` citations, which are mapped back to chunks |
| 8. Ground | `grounding.py` | Haiku checks that each claim is supported by its citations |
| 9. Retry and save | `query_pipeline.py` | If the answer is not grounded, it regenerates once with a stricter prompt. Then it saves the assistant message (answer, citations, intent, timings) |

`process_query_streaming` runs the same steps and streams the generation step to `/query/stream`.

## Data stores

- **Supabase Storage**: the original uploaded files.
- **Supabase Postgres** (`supabase/jobs.sql`, `migrations/`):
  - `jobs`: ingestion status, progress, warnings and costs. Published to Realtime for SSE.
  - `documents`: per-document metadata, summary, strategy, relevance and `content_hash`.
  - `chunks`: chunk text, heading path, contextual prefix, image descriptions and enrichment fields.
  - `copilots`, `profiles`: tenancy (client → copilots → documents).
  - `conversations`, `messages`: chat history for retrieval.
- **Qdrant**: one collection per copilot (`copilot_<copilot_id>`) holding named dense and sparse vectors, with chunk and document metadata as payload.

## LLM and model usage

Configured in `utils/config.py`. `llm_provider` selects either the Anthropic API directly or OpenRouter.

| Use | Default model |
|-----|---------------|
| Summary, strategy, vision, table correction, answer generation | Claude Sonnet 4.5 |
| Reformulation, routing, grounding, evaluation | Claude Haiku 4.5 |
| Dense embeddings | Cohere `embed-v4.0` (1024-d) |
| Reranking | Cohere `rerank-v3.5` |
| Sparse embeddings | `prithivida/Splade_PP_en_v1` (local, fastembed) |
| PDF/Office parsing | MinerU API (separate process), LlamaParse fallback |

## Deployment

- `Dockerfile`: python:3.11-slim image that runs `uvicorn api.main:app` on port 8000.
- MinerU runs as a separate service, reached through `MINERU_API_URL`.
- Configuration comes from environment variables. See `.env.example`.
