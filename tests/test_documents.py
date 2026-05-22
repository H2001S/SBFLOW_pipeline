import asyncio
from types import SimpleNamespace

import pytest

from models.document import (
    DocumentStrategy,
    DocumentSummaryOutput,
    RelevanceDecision,
    decide_relevance,
)
from models.extraction import (
    DetectedFormat,
    ExtractedPage,
    ExtractionQualityMetrics,
    ExtractionQualityResult,
    ExtractionResult,
)
from models.goal import GoalInput, PrimaryUseCase, Priority, UserRole
from services.documents import upsert_document_record


def test_document_summary_requires_exactly_three_sentences() -> None:
    valid = DocumentSummaryOutput(summary="First sentence. Second sentence. Third sentence.")
    assert valid.summary == "First sentence. Second sentence. Third sentence."

    with pytest.raises(ValueError):
        DocumentSummaryOutput(summary="First sentence. Second sentence.")


def test_document_strategy_rejects_invalid_chunk_sizes() -> None:
    with pytest.raises(ValueError):
        DocumentStrategy(
            chunk_boundaries=["heading"],
            never_split=["table"],
            semantic_unit="section",
            target_chunk_tokens=700,
            max_chunk_tokens=600,
            overlap_strategy="carry the final sentence into the next chunk",
            has_images=False,
            has_tables=True,
            language="en",
            relevance_score=88,
            relevance_reason="The document is well structured and directly useful for retrieval.",
        )


def test_document_strategy_normalizes_profile_defaults() -> None:
    strategy = DocumentStrategy(
        chunk_boundaries=["heading", "procedure"],
        never_split=["table", "image_caption"],
        semantic_unit="section",
        document_family="manual",
        secondary_driver="procedure",
        attach_rules=["step_heading_with_body", "faq_answer_with_question"],
        observed_traits=["step_sequences", "front_matter"],
        target_chunk_tokens=450,
        max_chunk_tokens=700,
        overlap_strategy="carry the final sentence into the next chunk",
        has_images=True,
        has_tables=True,
        language="en",
        relevance_score=88,
        relevance_reason="The document is well structured and directly useful for retrieval.",
    )

    assert strategy.document_family.value == "technical_manual"
    assert strategy.primary_driver.value == "section"
    assert strategy.secondary_driver.value == "procedure_group"
    assert strategy.fallback_driver.value == "paragraph_group"
    assert strategy.semantic_unit == "section"
    assert strategy.never_split == ["table_package", "figure_package"]


def test_decide_relevance_uses_three_tier_gate() -> None:
    assert decide_relevance(92, proceed_threshold=75, warn_threshold=45) == RelevanceDecision.PROCEED
    assert decide_relevance(60, proceed_threshold=75, warn_threshold=45) == RelevanceDecision.WARN_WAIT
    assert decide_relevance(10, proceed_threshold=75, warn_threshold=45) == RelevanceDecision.PAUSE


def test_upsert_document_record_persists_summary_and_strategy(monkeypatch) -> None:
    class FakeTable:
        def __init__(self) -> None:
            self.payload = None
            self.on_conflict = None

        def upsert(self, payload, on_conflict=None):
            self.payload = payload
            self.on_conflict = on_conflict
            return self

        def execute(self):
            return SimpleNamespace(data=[{"document_id": "doc-123", **self.payload}])

    fake_table = FakeTable()

    class FakeClient:
        def table(self, name: str):
            assert name == "documents"
            return fake_table

    monkeypatch.setattr("services.documents.get_supabase_client", lambda: FakeClient())

    extraction = ExtractionResult(
        detected_format=DetectedFormat.PDF,
        mime_type="application/pdf",
        parser="mineru:pipeline",
        pages=[
            ExtractedPage(
                page_number=1,
                text="Candidate summary",
                markdown="Candidate summary",
                char_count=17,
                has_tables=False,
                has_images=False,
            )
        ],
        structured_text="[[PAGE 1]]\nCandidate summary",
        images=[],
        quality=ExtractionQualityResult(
            quality_score=100,
            metrics=ExtractionQualityMetrics(
                avg_chars_per_page=17.0,
                garbled_char_ratio=0.0,
                has_tables_detected=False,
                has_images_detected=False,
                table_integrity_score=1.0,
            ),
        ),
    )
    goal_input = GoalInput(
        user_role=UserRole.RECRUITER,
        primary_use_case=PrimaryUseCase.CANDIDATE_SCREENING,
        priority=Priority.QUALITY,
    )
    strategy = DocumentStrategy(
        chunk_boundaries=["heading", "page_break"],
        never_split=["table"],
        semantic_unit="section",
        target_chunk_tokens=500,
        max_chunk_tokens=700,
        overlap_strategy="carry the final sentence into the next chunk",
        has_images=False,
        has_tables=False,
        language="en",
        relevance_score=91,
        relevance_reason="The document is directly useful for recruiter-focused retrieval.",
    )

    result = asyncio.run(
        upsert_document_record(
            job_id="job-123",
            client_id="client-1",
            copilot_id="copilot-1",
            goal_input=goal_input,
            goal="User role: Recruiter",
            file_path="documents/path.pdf",
            detected_format="pdf",
            extraction=extraction,
            summary="First sentence. Second sentence. Third sentence.",
            strategy=strategy,
            relevance_decision=RelevanceDecision.PROCEED,
        )
    )

    assert fake_table.on_conflict == "job_id"
    assert fake_table.payload["summary"] == "First sentence. Second sentence. Third sentence."
    assert fake_table.payload["strategy"]["semantic_unit"] == "section"
    assert fake_table.payload["relevance_decision"] == "proceed"
    assert result["document_id"] == "doc-123"
