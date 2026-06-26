import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from models.chunking import AssembledChunk, ChunkPlan
from models.document import DocumentStrategy, RelevanceDecision
from models.extraction import ExtractionResult, FormatDetectionResult
from models.goal import GoalInput
from utils.config import Settings, get_settings


def write_job_trace(
    *,
    job_id: str,
    status: str,
    file_name: str,
    file_path: str | None,
    goal_input: GoalInput,
    goal: str,
    client_id: str | None,
    copilot_id: str | None,
    warnings: list[str],
    detection: FormatDetectionResult | None = None,
    extraction: ExtractionResult | None = None,
    summary: str | None = None,
    strategy: DocumentStrategy | None = None,
    chunk_plan: ChunkPlan | None = None,
    assembled_chunks: list[AssembledChunk] | None = None,
    relevance_decision: RelevanceDecision | None = None,
    document_record: dict[str, Any] | None = None,
    error_message: str | None = None,
    vision_duration_seconds: float | None = None,
    contextual_prefix_duration_seconds: float | None = None,
    embedding_duration_seconds: float | None = None,
    cost_summary: dict[str, Any] | None = None,
    evaluation_results: list[dict[str, Any]] | None = None,
    final_quality_score: float | None = None,
) -> Path | None:
    settings = get_settings()
    if not settings.run_trace_enabled:
        return None

    run_dir = _resolve_trace_root(settings) / job_id
    run_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "job_id": job_id,
        "status": status,
        "file_name": file_name,
        "file_path": file_path,
        "client_id": client_id,
        "copilot_id": copilot_id,
        "goal_input": goal_input.model_dump(mode="json"),
        "goal": goal,
        "warnings": warnings,
        "error_message": error_message,
        "detected_format": detection.detected_format.value if detection is not None else None,
        "mime_type": detection.mime_type if detection is not None else None,
        "parser": extraction.parser if extraction is not None else None,
        "quality_score": extraction.quality.quality_score if extraction is not None else None,
        "relevance_score": strategy.relevance_score if strategy is not None else None,
        "relevance_decision": relevance_decision.value if relevance_decision is not None else None,
        "document_id": document_record.get("document_id") if document_record else None,
        "vision_duration_seconds": vision_duration_seconds,
        "contextual_prefix_duration_seconds": contextual_prefix_duration_seconds,
        "embedding_duration_seconds": embedding_duration_seconds,
        "retrieval_quality_score": final_quality_score,
        "eval_attempts": len(evaluation_results) if evaluation_results else 0,
        "cost": cost_summary,
        "generated_at": datetime.now(UTC).isoformat(),
    }
    _write_json(run_dir / "job.json", metadata)

    if extraction is not None:
        _write_json(run_dir / "extraction_result.json", extraction.model_dump(mode="json"))
        if extraction.structure_manifest is not None:
            _write_json(
                run_dir / "document_structure.json",
                extraction.structure_manifest.model_dump(mode="json"),
            )
        if extraction.structured_text:
            (run_dir / "structured_text.md").write_text(extraction.structured_text, encoding="utf-8")

    if summary:
        (run_dir / "summary.txt").write_text(summary, encoding="utf-8")

    if strategy is not None:
        _write_json(run_dir / "strategy.json", strategy.model_dump(mode="json"))

    if chunk_plan is not None:
        _write_json(run_dir / "chunk_plan.json", chunk_plan.model_dump(mode="json"))

    if assembled_chunks is not None:
        _write_json(
            run_dir / "assembled_chunks.json",
            [chunk.model_dump(mode="json") for chunk in assembled_chunks],
        )

    if document_record:
        _write_json(run_dir / "document_record.json", document_record)

    if evaluation_results:
        _write_json(run_dir / "evaluation_results.json", evaluation_results)

    if error_message:
        (run_dir / "error.txt").write_text(error_message, encoding="utf-8")

    return run_dir


def write_query_trace(
    *,
    conversation_id: str,
    query: str,
    client_id: str | None = None,
    copilot_id: str | None = None,
    reformulated: Any | None = None,
    routing: Any | None = None,
    document_ids: list | None = None,
    raw_chunks: list | None = None,
    reranked_chunks: list | None = None,
    expanded_chunks: list | None = None,
    context: Any | None = None,
    generated: Any | None = None,
    grounding: Any | None = None,
    final_answer: str | None = None,
    confidence: str | None = None,
    latency_ms: int | None = None,
    error_message: str | None = None,
    retried: bool = False,
) -> Path | None:
    """Write a full query trace to disk for debugging retrieval quality."""
    settings = get_settings()
    if not settings.query_trace_enabled:
        return None

    trace_root = _resolve_query_trace_root(settings)
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    run_dir = trace_root / conversation_id / ts
    run_dir.mkdir(parents=True, exist_ok=True)

    # ── summary.json — one-file overview ──
    summary: dict[str, Any] = {
        "conversation_id": conversation_id,
        "query": query,
        "client_id": client_id,
        "copilot_id": copilot_id,
        "latency_ms": latency_ms,
        "confidence": confidence,
        "final_answer": final_answer,
        "retried_generation": retried,
        "error": error_message,
        "generated_at": datetime.now(UTC).isoformat(),
    }

    if reformulated is not None:
        dump = reformulated.model_dump(mode="json") if hasattr(reformulated, "model_dump") else reformulated
        summary["reformulation"] = {
            "type": dump.get("type"),
            "intent": dump.get("intent"),
            "language": dump.get("language"),
            "reformulated_query": dump.get("reformulated_query"),
            "sub_queries": [sq.get("query") for sq in dump.get("sub_queries", [])] if dump.get("sub_queries") else None,
        }
        _write_json(run_dir / "reformulation.json", dump)

    if routing is not None:
        dump = routing.model_dump(mode="json") if hasattr(routing, "model_dump") else routing
        summary["routing"] = {
            "action": dump.get("action"),
            "document_count": len(dump.get("document_ids", [])),
            "candidate_count": len(dump.get("candidates", [])),
        }
        _write_json(run_dir / "routing.json", dump)
    elif document_ids is not None:
        summary["routing"] = {
            "action": "user_provided",
            "document_ids": [str(d) for d in document_ids],
        }

    if raw_chunks is not None:
        chunks_data = [c.model_dump(mode="json") if hasattr(c, "model_dump") else c for c in raw_chunks]
        summary["search"] = {
            "raw_chunk_count": len(raw_chunks),
        }
        _write_json(run_dir / "search_chunks.json", chunks_data)

    if reranked_chunks is not None:
        chunks_data = [c.model_dump(mode="json") if hasattr(c, "model_dump") else c for c in reranked_chunks]
        summary["reranking"] = {
            "reranked_count": len(reranked_chunks),
            "scores": [
                {
                    "chunk_id": c.get("chunk_id", "?") if isinstance(c, dict) else getattr(c, "chunk_id", "?"),
                    "rerank_score": c.get("rerank_score") if isinstance(c, dict) else getattr(c, "rerank_score", None),
                    "boosted_score": c.get("boosted_score") if isinstance(c, dict) else getattr(c, "boosted_score", None),
                }
                for c in (reranked_chunks if isinstance(reranked_chunks[0], dict) else [ch.model_dump(mode="json") for ch in reranked_chunks])
            ] if reranked_chunks else [],
        }
        _write_json(run_dir / "reranked_chunks.json", chunks_data)

    if expanded_chunks is not None:
        chunks_data = [c.model_dump(mode="json") if hasattr(c, "model_dump") else c for c in expanded_chunks]
        neighbor_count = sum(1 for c in expanded_chunks if (getattr(c, "is_neighbor", False) if hasattr(c, "is_neighbor") else (c.get("is_neighbor", False) if isinstance(c, dict) else False)))
        summary["expansion"] = {
            "expanded_count": len(expanded_chunks),
            "neighbor_count": neighbor_count,
        }
        _write_json(run_dir / "expanded_chunks.json", chunks_data)

    if context is not None:
        ctx_data = {
            "system_prompt": context.system_prompt if hasattr(context, "system_prompt") else None,
            "user_prompt": context.user_prompt if hasattr(context, "user_prompt") else None,
            "estimated_tokens": context.estimated_tokens if hasattr(context, "estimated_tokens") else None,
            "chunk_id_map_size": len(context.chunk_id_map) if hasattr(context, "chunk_id_map") else None,
        }
        summary["assembly"] = {
            "estimated_tokens": ctx_data["estimated_tokens"],
            "chunk_ids_in_context": ctx_data["chunk_id_map_size"],
        }
        _write_json(run_dir / "assembled_context.json", ctx_data)

    if generated is not None:
        dump = generated.model_dump(mode="json") if hasattr(generated, "model_dump") else generated
        summary["generation"] = {
            "answer_length": len(dump.get("answer", "")),
            "citation_count": len(dump.get("citations", [])),
            "used_chunk_ids": dump.get("used_chunk_ids", []),
        }
        _write_json(run_dir / "generation.json", dump)

    if grounding is not None:
        dump = grounding.model_dump(mode="json") if hasattr(grounding, "model_dump") else grounding
        summary["grounding"] = {
            "is_grounded": dump.get("is_grounded"),
            "confidence": dump.get("confidence"),
            "ungrounded_claims": dump.get("ungrounded_claims", []),
        }
        _write_json(run_dir / "grounding.json", dump)

    _write_json(run_dir / "summary.json", summary)

    if error_message:
        (run_dir / "error.txt").write_text(error_message, encoding="utf-8")

    return run_dir


def _resolve_query_trace_root(settings: Settings) -> Path:
    configured = Path(settings.query_trace_dir)
    if configured.is_absolute():
        return configured
    repo_root = Path(__file__).resolve().parent.parent
    return repo_root / configured


def _resolve_trace_root(settings: Settings) -> Path:
    configured = Path(settings.run_trace_dir)
    if configured.is_absolute():
        return configured
    repo_root = Path(__file__).resolve().parent.parent
    return repo_root / configured


def _write_json(path: Path, payload: dict[str, Any] | list[Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
