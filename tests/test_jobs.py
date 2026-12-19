import asyncio
from types import SimpleNamespace

from models.chunking import ChunkPlan
from models.document import DocumentStrategy
from models.extraction import (
    DetectedFormat,
    ExtractedPage,
    ExtractionQualityMetrics,
    ExtractionQualityResult,
    ExtractionResult,
    FormatDetectionResult,
)
from models.goal import GoalInput, PrimaryUseCase, Priority, UserRole
from services import jobs as jobs_service
from api.routes.jobs import _event_names_for_payload
from services.claude import _build_analysis_brief


def test_event_names_emit_relevance_decision_once() -> None:
    payload = {"status": "processing", "relevance_decision": "warn_wait"}
    assert _event_names_for_payload(payload, previous_relevance_decision=None) == [
        "progress",
        "relevance_warn_wait",
    ]
    assert _event_names_for_payload(payload, previous_relevance_decision="warn_wait") == ["progress"]


def test_build_analysis_brief_prioritizes_extra_context() -> None:
    goal_input = GoalInput(
        user_role=UserRole.OPERATIONS,
        primary_use_case=PrimaryUseCase.PIPELINE_REPORTING,
        priority=Priority.QUALITY,
        extra_context="I want users to chat with this technical documentation.",
    )

    brief = _build_analysis_brief(goal_input)

    assert "Primary objective:\nI want users to chat with this technical documentation." in brief
    assert "Secondary hints" in brief
    assert "Primary use case: pipeline reporting" in brief


def test_process_job_runs_summary_analysis_and_gate(monkeypatch) -> None:
    updates: list[dict] = []
    traces: list[dict] = []

    async def fake_update_job(job_id: str, fields: dict):
        updates.append(fields)
        return {"job_id": job_id, **fields}

    async def fake_extract_document(**kwargs):
        detection = FormatDetectionResult(
            detected_format=DetectedFormat.PDF,
            mime_type="application/pdf",
            description="pdf document",
        )
        extraction = ExtractionResult(
            detected_format=DetectedFormat.PDF,
            mime_type="application/pdf",
            parser="mineru:pipeline",
            pages=[
                ExtractedPage(
                    page_number=1,
                    text="Candidate summary",
                    markdown="# Candidate summary",
                    char_count=17,
                    has_tables=False,
                    has_images=False,
                )
            ],
            structured_text="[[PAGE 1]]\n# Candidate summary",
            images=[],
            quality=ExtractionQualityResult(
                quality_score=95,
                metrics=ExtractionQualityMetrics(
                    avg_chars_per_page=17.0,
                    garbled_char_ratio=0.0,
                    has_tables_detected=False,
                    has_images_detected=False,
                    table_integrity_score=1.0,
                ),
            ),
        )
        return detection, extraction

    async def fake_generate_document_summary(**kwargs):
        return "First sentence. Second sentence. Third sentence."

    async def fake_analyze_document(**kwargs):
        return DocumentStrategy(
            chunk_boundaries=["heading", "page_break"],
            never_split=["table"],
            semantic_unit="section",
            target_chunk_tokens=450,
            max_chunk_tokens=700,
            overlap_strategy="carry the final sentence into the next chunk",
            has_images=False,
            has_tables=False,
            language="en",
            relevance_score=82,
            relevance_reason="The document is clean and suitable for retrieval.",
        )

    async def fake_upsert_document_record(**kwargs):
        return {"document_id": "doc-001"}

    def fake_build_chunk_plan(**kwargs):
        return ChunkPlan.model_validate(
            {
                "planner_version": "v1",
                "parser": "mineru:pipeline",
                "detected_format": "pdf",
                "document_family": "general_reference",
                "primary_driver": "section",
                "secondary_driver": None,
                "fallback_driver": "paragraph_group",
                "semantic_unit": "section",
                "target_chunk_tokens": 450,
                "max_chunk_tokens": 700,
                "overlap_strategy": "carry the final sentence into the next chunk",
                "estimated_overlap_tokens": 56,
                "chunk_boundaries_applied": ["heading", "page_break"],
                "never_split_applied": ["table"],
                "attach_rules_applied": ["step_heading_with_body"],
                "observed_traits": ["front_matter"],
                "profile_confidence": 0.8,
                "repair_actions": [],
                "total_chunks": 1,
                "total_blocks": 1,
                "total_estimated_tokens": 120,
                "chunks": [
                    {
                        "chunk_id": "chunk-0001",
                        "chunk_index": 0,
                        "semantic_unit": "section",
                        "page_start": 1,
                        "page_end": 1,
                        "block_count": 1,
                        "start_block_id": "p1-b0",
                        "end_block_id": "p1-b0",
                        "block_ids": ["p1-b0"],
                        "overlap_from_previous_block_ids": [],
                        "heading_path": ["Candidate summary"],
                        "preview": "Candidate summary",
                        "char_count": 17,
                        "estimated_tokens": 120,
                        "has_tables": False,
                        "has_images": False,
                        "boundary_signals": ["heading"],
                        "split_reason": "document_end",
                        "exceeds_max_tokens": False,
                    }
                ],
            }
        )

    def fake_write_job_trace(**kwargs):
        traces.append(kwargs)

    monkeypatch.setattr(jobs_service, "update_job", fake_update_job)
    monkeypatch.setattr(jobs_service, "extract_document", fake_extract_document)
    monkeypatch.setattr(jobs_service, "generate_document_summary", fake_generate_document_summary)

    async def fake_generate_short_description(**kwargs):
        return "A candidate resume."

    monkeypatch.setattr(
        jobs_service, "generate_short_description", fake_generate_short_description
    )
    monkeypatch.setattr(jobs_service, "analyze_document", fake_analyze_document)
    monkeypatch.setattr(jobs_service, "build_chunk_plan", fake_build_chunk_plan)
    monkeypatch.setattr(jobs_service, "upsert_document_record", fake_upsert_document_record)
    monkeypatch.setattr(jobs_service, "assemble_chunks", lambda **kwargs: [])

    # Steps 3.5, 3.6, 7 and 8 call Claude. They are exercised by their own
    # suites; here they are stubbed so this test covers the orchestration
    # (summary -> analysis -> relevance gate -> plan -> store) in isolation.
    async def fake_reclassify_heading_levels(**kwargs):
        return kwargs.get("manifest")

    async def fake_correct_tables_in_manifest(**kwargs):
        return kwargs.get("manifest")

    async def fake_enrich_chunks_with_image_descriptions(**kwargs):
        return kwargs.get("chunks", [])

    async def fake_generate_contextual_prefixes(**kwargs):
        return kwargs.get("chunks", [])

    monkeypatch.setattr(
        jobs_service, "reclassify_heading_levels", fake_reclassify_heading_levels
    )
    monkeypatch.setattr(
        jobs_service, "correct_tables_in_manifest", fake_correct_tables_in_manifest
    )
    monkeypatch.setattr(
        jobs_service,
        "enrich_chunks_with_image_descriptions",
        fake_enrich_chunks_with_image_descriptions,
    )
    monkeypatch.setattr(
        jobs_service, "generate_contextual_prefixes", fake_generate_contextual_prefixes
    )

    async def fake_store_chunks(**kwargs):
        pass

    monkeypatch.setattr(jobs_service, "store_chunks", fake_store_chunks)
    monkeypatch.setattr(jobs_service, "write_job_trace", fake_write_job_trace)
    monkeypatch.setattr(
        jobs_service,
        "get_settings",
        lambda: SimpleNamespace(
            document_relevance_proceed_threshold=75.0,
            document_relevance_warn_threshold=45.0,
            eval_enabled=True,
            eval_max_attempts=3,
            eval_quality_threshold=70.0,
            eval_sample_count=10,
            eval_min_chunk_chars=50,
            embedding_enabled=True,
        ),
    )

    asyncio.run(
        jobs_service.process_job(
            job_id="job-001",
            file_name="resume.pdf",
            file_bytes=b"pdf-bytes",
            goal_input=GoalInput(
                user_role=UserRole.RECRUITER,
                primary_use_case=PrimaryUseCase.CANDIDATE_SCREENING,
                priority=Priority.QUALITY,
            ),
            client_id="client-1",
            copilot_id="copilot-1",
            file_path="documents/path.pdf",
        )
    )

    final_update = updates[-1]
    assert final_update["status"] == "completed"
    assert final_update["document_id"] == "doc-001"
    assert final_update["relevance_score"] == 82
    assert final_update["relevance_decision"] == "proceed"
    assert final_update["extraction_result"]["parser"] == "mineru:pipeline"
    assert traces[-1]["status"] == "completed"
    assert traces[-1]["summary"] == "First sentence. Second sentence. Third sentence."
    assert traces[-1]["chunk_plan"].total_chunks == 1
    assert traces[-1]["document_record"]["document_id"] == "doc-001"


def test_process_job_writes_failure_trace(monkeypatch) -> None:
    updates: list[dict] = []
    traces: list[dict] = []

    async def fake_update_job(job_id: str, fields: dict):
        updates.append(fields)
        return {"job_id": job_id, **fields}

    async def fake_extract_document(**kwargs):
        raise RuntimeError("Claude or extraction failed")

    def fake_write_job_trace(**kwargs):
        traces.append(kwargs)

    monkeypatch.setattr(jobs_service, "update_job", fake_update_job)
    monkeypatch.setattr(jobs_service, "extract_document", fake_extract_document)
    monkeypatch.setattr(jobs_service, "write_job_trace", fake_write_job_trace)

    asyncio.run(
        jobs_service.process_job(
            job_id="job-002",
            file_name="resume.pdf",
            file_bytes=b"pdf-bytes",
            goal_input=GoalInput(
                user_role=UserRole.RECRUITER,
                primary_use_case=PrimaryUseCase.CANDIDATE_SCREENING,
                priority=Priority.QUALITY,
            ),
            client_id="client-1",
            copilot_id="copilot-1",
            file_path="documents/path.pdf",
        )
    )

    assert updates[-1]["status"] == "failed"
    assert traces[-1]["status"] == "failed"
    assert traces[-1]["error_message"] == "Claude or extraction failed"
