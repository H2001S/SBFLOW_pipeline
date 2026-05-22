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
