import asyncio
import logging
import time
from datetime import UTC, datetime
from typing import Any, AsyncIterator
from uuid import uuid4

logger = logging.getLogger(__name__)

from models.document import RelevanceDecision, decide_relevance
from models.extraction import ExtractionResult
from models.goal import GoalInput
from services.claude import analyze_document, generate_document_summary, generate_short_description
from services.chunking import assemble_chunks, build_chunk_plan
from services.contextual import generate_contextual_prefixes
from services.diagnosis import apply_diagnosis_to_strategy, diagnose_and_adjust_strategy
from services.documents import store_chunks, upsert_document_record
from services.embedding import EmbeddingDocumentContext, embed_and_store_vectors
from services.evaluation import evaluate_retrieval_quality
from services.extraction import extract_document
from services.hierarchy import reclassify_heading_levels
from services.table_correction import correct_tables_in_manifest
from services.goals import construct_goal
from services.vision import enrich_chunks_with_image_descriptions
from services.storage import upload_bytes_to_supabase_storage
from services.traces import write_job_trace
from utils.config import get_settings
from utils.costs import CostTracker, set_cost_tracker
from utils.supabase import get_supabase_client, get_supabase_realtime_client


async def create_job(
    *,
    file_name: str,
    file_bytes: bytes,
    content_type: str | None,
    client_id: str | None,
    copilot_id: str | None,
    goal_input: GoalInput,
) -> dict[str, Any]:
    upload_result = upload_bytes_to_supabase_storage(
        payload=file_bytes,
        filename=file_name,
        content_type=content_type,
    )
    goal = construct_goal(goal_input)

    job_id = str(uuid4())
    payload = {
        "job_id": job_id,
        "client_id": client_id,
        "copilot_id": copilot_id,
        "goal_input": goal_input.model_dump(mode="json"),
        "goal": goal,
        "file_path": upload_result["storage_path"],
        "detected_format": None,
        "document_id": None,
        "warnings": [],
        "extraction_result": None,
        "status": "queued",
        "progress": 0,
        "quality_score": None,
        "relevance_score": None,
        "relevance_decision": None,
        "attempt": 0,
        "error_message": None,
        "completed_at": None,
    }

    client = get_supabase_client()
    response = client.table("jobs").insert(payload).execute()
    if not response.data:
        raise RuntimeError("Supabase did not return the inserted job row")
    return response.data[0]


async def process_job(
    *,
    job_id: str,
    file_name: str,
    file_bytes: bytes,
    goal_input: GoalInput,
    client_id: str | None,
    copilot_id: str | None,
    file_path: str,
    display_name: str | None = None,
    content_hash: str | None = None,
) -> None:
    settings = get_settings()
    warnings: list[str] = []
    goal = construct_goal(goal_input)
    detection = None
    extraction = None
    summary = None
    strategy = None
    chunk_plan = None
    assembled_chunks = None
    document = None
    relevance_decision = None
    vision_duration_seconds = None
    contextual_prefix_duration_seconds = None
    embedding_duration_seconds = None
    evaluation_results: list[dict[str, Any]] = []
    final_quality_score: float | None = None

    async def set_progress(progress: int) -> None:
        await update_job(job_id, {"status": "processing", "progress": progress})

    async def push_warning(message: str) -> None:
        warnings.append(message)
        await update_job(job_id, {"warnings": warnings, "progress": 75})

    cost_tracker = CostTracker()
    set_cost_tracker(cost_tracker)

    try:
        logger.info("[%s] Starting pipeline for '%s'", job_id, file_name)
        await update_job(job_id, {"status": "processing", "progress": 5, "attempt": 1})

        logger.info("[%s] Step 1/9: Extracting document", job_id)
        extraction_start = time.monotonic()
        detection, extraction = await extract_document(
            file_name=file_name,
            file_bytes=file_bytes,
            on_progress=set_progress,
            on_warning=push_warning,
        )
        logger.info(
            "[%s] Extraction complete — format=%s parser=%s pages=%d chars=%d (%.1fs)",
            job_id, detection.detected_format.value, extraction.parser,
            len(extraction.pages),
            sum(p.char_count for p in extraction.pages),
            time.monotonic() - extraction_start,
        )
        warnings.extend([warning for warning in extraction.warnings if warning not in warnings])
        await update_job(job_id, {"status": "processing", "progress": 92})

        logger.info("[%s] Step 2/9: Generating summary", job_id)
        summary_start = time.monotonic()
        summary = await generate_document_summary(
            file_name=file_name,
            detected_format=detection.detected_format,
            extraction=extraction,
        )
        logger.info("[%s] Summary generated (%.1fs)", job_id, time.monotonic() - summary_start)

        logger.info("[%s] Generating short description", job_id)
        short_description = await generate_short_description(summary=summary)
        logger.info("[%s] Short description: %s", job_id, short_description)
        await update_job(job_id, {"status": "processing", "progress": 95})

        logger.info("[%s] Step 3/9: Analyzing document strategy", job_id)
        strategy_start = time.monotonic()
        strategy = await analyze_document(
            file_name=file_name,
            goal_input=goal_input,
            detected_format=detection.detected_format,
            extraction=extraction,
            summary=summary,
        )
        logger.info(
            "[%s] Strategy complete — family=%s driver=%s target=%d max=%d relevance=%.0f (%.1fs)",
            job_id, strategy.document_family, strategy.primary_driver,
            strategy.target_chunk_tokens, strategy.max_chunk_tokens,
            strategy.relevance_score, time.monotonic() - strategy_start,
        )

        logger.info("[%s] Step 3.5/9: Reclassifying heading hierarchy", job_id)
        extraction.structure_manifest = await reclassify_heading_levels(
            manifest=extraction.structure_manifest,
        )

        logger.info("[%s] Step 3.6/9: Correcting malformed tables", job_id)
        table_correction_start = time.monotonic()
        if extraction.structure_manifest is not None:
            try:
                extraction.structure_manifest = await correct_tables_in_manifest(
                    manifest=extraction.structure_manifest,
                    file_bytes=file_bytes,
                )
                logger.info(
                    "[%s] Table correction done (%.1fs)",
                    job_id, time.monotonic() - table_correction_start,
                )
            except Exception as exc:
                logger.warning(
                    "[%s] Table correction failed, continuing with original: %s",
                    job_id, exc,
                )
        else:
            logger.info("[%s] No structure manifest, skipping table correction", job_id)

        logger.info("[%s] Step 4/9: Building chunk plan", job_id)
        chunk_plan = build_chunk_plan(
            detected_format=detection.detected_format,
            extraction=extraction,
            strategy=strategy,
        )
        logger.info(
            "[%s] Chunk plan built — %d chunks, %d total tokens",
            job_id, chunk_plan.total_chunks, chunk_plan.total_estimated_tokens,
        )
        relevance_decision = _classify_relevance_decision(strategy.relevance_score)
        await update_job(
            job_id,
            {
                "status": "processing",
                "progress": 97,
                "relevance_score": strategy.relevance_score,
                "relevance_decision": relevance_decision.value,
            },
        )
        logger.info(
            "[%s] Step 5/9: Upserting document record (relevance=%s)",
            job_id, relevance_decision.value,
        )
        document = await upsert_document_record(
            job_id=job_id,
            client_id=client_id,
            copilot_id=copilot_id,
            goal_input=goal_input,
            goal=goal,
            file_path=file_path,
            detected_format=detection.detected_format.value,
            extraction=extraction,
            summary=summary,
            short_description=short_description,
            strategy=strategy,
            relevance_decision=relevance_decision,
            display_name=display_name,
            content_hash=content_hash,
        )
        document_id = str(document.get("document_id") or "")
        logger.info("[%s] Document record created — document_id=%s", job_id, document_id)

        logger.info("[%s] Step 6/9: Assembling chunks", job_id)
        assembled_chunks = assemble_chunks(
            chunk_plan=chunk_plan,
            extraction=extraction,
            document_id=document_id,
        )
        logger.info("[%s] Assembled %d chunks", job_id, len(assembled_chunks))

        logger.info("[%s] Step 7/9: Vision enrichment", job_id)
        vision_start = time.monotonic()
        assembled_chunks = await enrich_chunks_with_image_descriptions(
            chunks=assembled_chunks,
            images=extraction.images,
        )
        vision_duration_seconds = round(time.monotonic() - vision_start, 2)
        vision_enriched_count = sum(1 for c in assembled_chunks if c.vision_enriched)
        logger.info(
            "[%s] Vision enrichment done — %d/%d chunks enriched (%.1fs)",
            job_id, vision_enriched_count, len(assembled_chunks), vision_duration_seconds,
        )

        logger.info("[%s] Step 8/9: Generating contextual prefixes", job_id)
        contextual_prefix_start = time.monotonic()
        assembled_chunks = await generate_contextual_prefixes(
            chunks=assembled_chunks, summary=summary,
        )
        contextual_prefix_duration_seconds = round(time.monotonic() - contextual_prefix_start, 2)
        prefixed_count = sum(1 for c in assembled_chunks if c.contextual_prefix)
        logger.info(
            "[%s] Contextual prefixes done — %d/%d chunks prefixed (%.1fs)",
            job_id, prefixed_count, len(assembled_chunks), contextual_prefix_duration_seconds,
        )

        logger.info("[%s] Step 9/9: Storing chunks and embedding vectors", job_id)
        await store_chunks(document_id=document_id, chunks=assembled_chunks)
        embedding_start = time.monotonic()
        await embed_and_store_vectors(
            chunks=assembled_chunks,
            document_id=document_id,
            doc_context=EmbeddingDocumentContext(
                document_name=file_name,
                client_id=client_id,
                copilot_id=copilot_id,
                language=strategy.language,
                doc_summary=summary,
            ),
        )
        embedding_duration_seconds = round(time.monotonic() - embedding_start, 2)
        logger.info("[%s] Embedding complete (%.1fs)", job_id, embedding_duration_seconds)

        if settings.eval_enabled and settings.embedding_enabled and assembled_chunks:
            logger.info("[%s] Starting retrieval quality evaluation", job_id)
            for eval_attempt in range(1, settings.eval_max_attempts + 1):
                logger.info("[%s] Eval attempt %d/%d", job_id, eval_attempt, settings.eval_max_attempts)
                eval_start = time.monotonic()
                eval_result = await evaluate_retrieval_quality(
                    chunks=assembled_chunks,
                    document_id=document_id,
                    client_id=client_id,
                    copilot_id=copilot_id,
                    attempt=eval_attempt,
                )
                evaluation_results.append(eval_result.model_dump(mode="json"))
                final_quality_score = eval_result.quality_score
                logger.info(
                    "[%s] Eval attempt %d: score=%.1f%% (%d/%d hits) (%.1fs)",
                    job_id, eval_attempt, eval_result.quality_score,
                    eval_result.hits, eval_result.total_pairs,
                    time.monotonic() - eval_start,
                )

                if eval_result.quality_score >= settings.eval_quality_threshold:
                    logger.info("[%s] Retrieval quality above threshold (%.0f%% >= %.0f%%)",
                                job_id, eval_result.quality_score, settings.eval_quality_threshold)
                    break

                if eval_attempt >= settings.eval_max_attempts:
                    logger.warning(
                        "[%s] Retrieval quality %.0f%% still below threshold after %d attempts",
                        job_id, eval_result.quality_score, settings.eval_max_attempts,
                    )
                    warnings.append(
                        f"Retrieval quality {eval_result.quality_score:.0f}% "
                        f"below threshold after {settings.eval_max_attempts} attempts"
                    )
                    break

                failed_pairs = [p for p in eval_result.pairs if not p.hit]
                logger.info(
                    "[%s] Diagnosing %d failed pairs and adjusting strategy",
                    job_id, len(failed_pairs),
                )
                diagnosis = await diagnose_and_adjust_strategy(
                    failed_pairs=failed_pairs,
                    chunks=assembled_chunks,
                    current_strategy=strategy,
                    quality_score=eval_result.quality_score,
                    attempt=eval_attempt,
                )
                strategy = apply_diagnosis_to_strategy(strategy, diagnosis)
                logger.info(
                    "[%s] Strategy adjusted — target=%d max=%d driver=%s diagnosis: %s",
                    job_id, strategy.target_chunk_tokens, strategy.max_chunk_tokens,
                    strategy.primary_driver, diagnosis.diagnosis[:120],
                )

                logger.info("[%s] Re-chunking with adjusted strategy", job_id)
                chunk_plan = build_chunk_plan(
                    detected_format=detection.detected_format,
                    extraction=extraction,
                    strategy=strategy,
                )
                assembled_chunks = assemble_chunks(
                    chunk_plan=chunk_plan,
                    extraction=extraction,
                    document_id=document_id,
                )
                logger.info("[%s] Re-chunked into %d chunks, regenerating prefixes", job_id, len(assembled_chunks))
                assembled_chunks = await generate_contextual_prefixes(
                    chunks=assembled_chunks, summary=summary,
                )
                await store_chunks(document_id=document_id, chunks=assembled_chunks)
                logger.info("[%s] Re-embedding vectors", job_id)
                await embed_and_store_vectors(
                    chunks=assembled_chunks,
                    document_id=document_id,
                    doc_context=EmbeddingDocumentContext(
                        document_name=file_name,
                        client_id=client_id,
                        copilot_id=copilot_id,
                        language=strategy.language,
                        doc_summary=summary,
                    ),
                )

        logger.info("[%s] Pipeline complete — marking job as completed", job_id)
        await _complete_job(
            job_id=job_id,
            detection_format=detection.detected_format.value,
            extraction=extraction,
            warnings=warnings,
            document_id=str(document.get("document_id") or ""),
            relevance_score=strategy.relevance_score,
            relevance_decision=relevance_decision,
        )
        _write_trace_best_effort(
            job_id=job_id,
            status="completed",
            file_name=file_name,
            file_path=file_path,
            goal_input=goal_input,
            goal=goal,
            client_id=client_id,
            copilot_id=copilot_id,
            warnings=warnings,
            detection=detection,
            extraction=extraction,
            summary=summary,
            strategy=strategy,
            chunk_plan=chunk_plan,
            assembled_chunks=assembled_chunks,
            relevance_decision=relevance_decision,
            document_record=document,
            vision_duration_seconds=vision_duration_seconds,
            contextual_prefix_duration_seconds=contextual_prefix_duration_seconds,
            embedding_duration_seconds=embedding_duration_seconds,
            cost_summary=cost_tracker.summarize(),
            evaluation_results=evaluation_results or None,
            final_quality_score=final_quality_score,
        )
    except Exception as exc:
        logger.error("[%s] Pipeline failed: %s", job_id, exc, exc_info=True)
        warnings = warnings or []
        await update_job(
            job_id,
            {
                "status": "failed",
                "progress": 100,
                "error_message": str(exc),
                "warnings": warnings,
                "completed_at": datetime.now(UTC).isoformat(),
            },
        )
        _write_trace_best_effort(
            job_id=job_id,
            status="failed",
            file_name=file_name,
            file_path=file_path,
            goal_input=goal_input,
            goal=goal,
            client_id=client_id,
            copilot_id=copilot_id,
            warnings=warnings,
            detection=detection,
            extraction=extraction,
            summary=summary,
            strategy=strategy,
            chunk_plan=chunk_plan,
            assembled_chunks=assembled_chunks,
            relevance_decision=relevance_decision,
            document_record=document,
            error_message=str(exc),
            vision_duration_seconds=vision_duration_seconds,
            contextual_prefix_duration_seconds=contextual_prefix_duration_seconds,
            embedding_duration_seconds=embedding_duration_seconds,
            cost_summary=cost_tracker.summarize(),
            evaluation_results=evaluation_results or None,
            final_quality_score=final_quality_score,
        )


async def _complete_job(
    *,
    job_id: str,
    detection_format: str,
    extraction: ExtractionResult,
    warnings: list[str],
    document_id: str,
    relevance_score: float,
    relevance_decision: RelevanceDecision,
) -> None:
    await update_job(
        job_id,
        {
            "status": "completed",
            "progress": 100,
            "detected_format": detection_format,
            "document_id": document_id or None,
            "quality_score": extraction.quality.quality_score,
            "relevance_score": relevance_score,
            "relevance_decision": relevance_decision.value,
            "warnings": warnings,
            "extraction_result": extraction.model_dump(mode="json"),
            "completed_at": datetime.now(UTC).isoformat(),
        },
    )


async def fetch_job(job_id: str) -> dict[str, Any] | None:
    client = get_supabase_client()
    response = (
        client.table("jobs")
        .select("*")
        .eq("job_id", job_id)
        .limit(1)
        .execute()
    )
    if not response.data:
        return None
    return response.data[0]


async def update_job(job_id: str, fields: dict[str, Any]) -> dict[str, Any] | None:
    client = get_supabase_client()
    response = client.table("jobs").update(fields).eq("job_id", job_id).execute()
    if not response.data:
        return None
    return response.data[0]


def _classify_relevance_decision(relevance_score: float) -> RelevanceDecision:
    settings = get_settings()
    return decide_relevance(
        relevance_score,
        proceed_threshold=float(settings.document_relevance_proceed_threshold),
        warn_threshold=float(settings.document_relevance_warn_threshold),
    )


def _write_trace_best_effort(**kwargs) -> None:
    try:
        write_job_trace(**kwargs)
    except Exception as exc:
        print(f"Failed to write run trace for job {kwargs.get('job_id')}: {exc}")


async def stream_job_progress(job_id: str) -> AsyncIterator[dict[str, Any]]:
    client = await get_supabase_realtime_client()
    query_client = get_supabase_client()
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    done = asyncio.Event()

    def handle_change(payload: dict[str, Any]) -> None:
        row = payload.get("new") or payload.get("old") or {}
        if row.get("job_id") != job_id:
            return
        queue.put_nowait(row)
        if row.get("status") in {"completed", "failed"}:
            done.set()

    channel = client.channel(f"jobs-progress-{job_id}")
    await (
        channel.on_postgres_changes(
            "UPDATE",
            schema="public",
            table="jobs",
            filter=f"job_id=eq.{job_id}",
            callback=handle_change,
        )
        .on_postgres_changes(
            "INSERT",
            schema="public",
            table="jobs",
            filter=f"job_id=eq.{job_id}",
            callback=handle_change,
        )
        .subscribe()
    )

    try:
        while not done.is_set():
            try:
                payload = await asyncio.wait_for(queue.get(), timeout=15)
            except asyncio.TimeoutError:
                response = (
                    query_client.table("jobs")
                    .select("*")
                    .eq("job_id", job_id)
                    .limit(1)
                    .execute()
                )
                current = response.data[0] if response.data else None
                if current is None:
                    break
                yield current
                if current.get("status") in {"completed", "failed"}:
                    break
                continue

            yield payload
    finally:
        await client.remove_channel(channel)
