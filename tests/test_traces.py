import json
from pathlib import Path
from types import SimpleNamespace

from models.chunking import ChunkPlan
from models.document import (
    DocumentStrategy,
    DocumentStructureManifest,
    RelevanceDecision,
)
from models.extraction import (
    DetectedFormat,
    ExtractedPage,
    ExtractionQualityMetrics,
    ExtractionQualityResult,
    ExtractionResult,
    FormatDetectionResult,
)
from models.goal import GoalInput, PrimaryUseCase, Priority, UserRole
from services.traces import write_job_trace


def test_write_job_trace_creates_readable_artifacts(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "services.traces.get_settings",
        lambda: SimpleNamespace(run_trace_enabled=True, run_trace_dir=str(tmp_path)),
    )

    goal_input = GoalInput(
        user_role=UserRole.RECRUITER,
        primary_use_case=PrimaryUseCase.CANDIDATE_SCREENING,
        priority=Priority.QUALITY,
    )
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
        structure_manifest=DocumentStructureManifest.model_validate(
            {
                "parser": "mineru:pipeline",
                "detected_format": "pdf",
                "page_count": 1,
                "total_blocks": 1,
                "total_chars": 17,
                "heading_count": 1,
                "table_count": 0,
                "image_count": 0,
                "block_type_counts": {"title": 1},
                "headings": [
                    {
                        "block_id": "p1-b0",
                        "page_number": 1,
                        "level": 1,
                        "title": "Candidate summary",
                    }
                ],
                "pages": [
                    {
                        "page_number": 1,
                        "block_count": 1,
                        "char_count": 17,
                        "has_tables": False,
                        "has_images": False,
                        "headings": ["Candidate summary"],
                        "blocks": [
                            {
                                "block_id": "p1-b0",
                                "page_number": 1,
                                "block_index": 0,
                                "block_type": "title",
                                "structural_role": "heading",
                                "heading_level": 1,
                                "heading_path": ["Candidate summary"],
                                "text_preview": "Candidate summary",
                                "char_count": 17,
                                "has_table": False,
                                "has_image": False,
                                "bbox": None,
                                "image_relative_path": None,
                            }
                        ],
                    }
                ],
            }
        ),
    )
    strategy = DocumentStrategy(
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
        relevance_reason="The document is well structured for retrieval.",
    )
    chunk_plan = ChunkPlan.model_validate(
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

    run_dir = write_job_trace(
        job_id="job-001",
        status="completed",
        file_name="resume.pdf",
        file_path="documents/path.pdf",
        goal_input=goal_input,
        goal="User role: Recruiter",
        client_id="client-1",
        copilot_id="copilot-1",
        warnings=["Minor warning"],
        detection=detection,
        extraction=extraction,
        summary="First sentence. Second sentence. Third sentence.",
        strategy=strategy,
        chunk_plan=chunk_plan,
        relevance_decision=RelevanceDecision.PROCEED,
        document_record={"document_id": "doc-001"},
    )

    assert run_dir == Path(tmp_path) / "job-001"
    assert (run_dir / "job.json").exists()
    assert (run_dir / "extraction_result.json").exists()
    assert (run_dir / "document_structure.json").exists()
    assert (run_dir / "chunk_plan.json").exists()
    assert (run_dir / "structured_text.md").read_text(encoding="utf-8").startswith("[[PAGE 1]]")
    assert (run_dir / "summary.txt").read_text(encoding="utf-8") == "First sentence. Second sentence. Third sentence."
    strategy_payload = json.loads((run_dir / "strategy.json").read_text(encoding="utf-8"))
    assert strategy_payload["semantic_unit"] == "section"
    assert strategy_payload["relevance_reason"] == "The document is well structured for retrieval."
    chunk_plan_payload = json.loads((run_dir / "chunk_plan.json").read_text(encoding="utf-8"))
    assert chunk_plan_payload["total_chunks"] == 1
    assert chunk_plan_payload["chunks"][0]["chunk_id"] == "chunk-0001"
    structure_payload = json.loads((run_dir / "document_structure.json").read_text(encoding="utf-8"))
    assert structure_payload["total_blocks"] == 1
    assert structure_payload["headings"][0]["title"] == "Candidate summary"
    job_payload = json.loads((run_dir / "job.json").read_text(encoding="utf-8"))
    assert job_payload["relevance_decision"] == "proceed"
