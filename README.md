# SBFLOW Pipeline

FastAPI scaffold for document ingestion jobs backed by Supabase Storage, Supabase Postgres, and Qdrant.

## Structure

- `api/`: FastAPI app and route wiring
- `services/`: ingestion and job orchestration services
- `agents/`: reserved for later agent workflows
- `models/`: shared Pydantic models
- `utils/`: settings and infrastructure clients
- `tests/`: smoke tests
- `supabase/`: SQL bootstrap for storage and tables

## Quick start

### Local

```bash
/opt/homebrew/bin/python3.13 -m venv myenv
source myenv/bin/activate
cp .env.example .env   # fill in your credentials
pip install hf_transfer
export HF_TOKEN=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
python scripts/setup.py   # installs deps + downloads ML models
uvicorn api.main:app --reload
```

### Docker

```bash
docker build -t sbflow-pipeline .
docker run --env-file .env -p 8000:8000 sbflow-pipeline

docker run -d --env-file .env -p 8000:8000 --name sbflow sbflow-pipeline
docker logs -f sbflow
```

Run MinerU separately on the local endpoint configured for this app:

```bash
mineru-api --host 127.0.0.1 --port 8001
```

## Before running

1. Copy `.env.example` to `.env` and fill in your credentials.
2. Apply `supabase/jobs.sql` in the Supabase SQL Editor.
3. Ensure the `jobs` table is added to the `supabase_realtime` publication.
4. Run `python -c "from utils.qdrant import ensure_documents_collection; ensure_documents_collection()"` once to create the Qdrant collection.
5. Make sure `MINERU_API_URL` points to your running MinerU instance (default: `http://127.0.0.1:8001`).
6. The default MinerU backend is `pipeline`. Override `MINERU_BACKEND` in `.env` if needed.
7. Set `OPENROUTER_API_KEY` or `ANTHROPIC_KEY` for Claude-backed summary and strategy analysis. If both are set, OpenRouter is used first.
8. Each ingest run writes local trace artifacts under `run_traces/<job_id>/` by default. Override with `RUN_TRACE_DIR` or disable with `RUN_TRACE_ENABLED=false`.

## Evaluate Claude Output

Run the bundled quality check on the local extraction examples:

```bash
python evaluate_document_agents.py
```

Override the goal context while testing:

```bash
python evaluate_document_agents.py --user-role recruiter --primary-use-case candidate_screening --priority quality
```
