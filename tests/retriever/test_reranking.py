"""Tests for reranking with intent boost."""

from __future__ import annotations

import asyncio
import os
from uuid import UUID, uuid4

import pytest

from models.retrieval import (
    ReformulatedQuery,
    RetrievedChunk,
    SubQuery,
)
from services.retriever.reranking import (
    INTENT_BOOST_TABLE,
    _build_chunk_text_for_rerank,
    _compute_intent_boost,
    rerank_chunks,
)


TEST_CLIENT_ID = os.getenv("TEST_CLIENT_ID", "")
TEST_COPILOT_ID = os.getenv("TEST_COPILOT_ID", "")
TEST_DOCUMENT_ID = os.getenv("TEST_DOCUMENT_ID", "")


def _make_chunk(
    *,
    chunk_id: str = "chunk_test",
    text: str = "Sample chunk text for testing.",
    contextual_prefix: str = "",
    primary_intent: str = "other",
    has_procedure: bool = False,
    has_warning: bool = False,
    has_specification: bool = False,
    source_sub_query: str | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=UUID("12345678-1234-5678-1234-567812345678"),
        document_name="Test Doc",
        chunk_index=0,
        text=text,
        contextual_prefix=contextual_prefix,
        page_start=1,
        page_end=1,
        section_hierarchy=[],
        has_procedure=has_procedure,
        has_warning=has_warning,
        has_specification=has_specification,
        primary_intent=primary_intent,
        has_table=False,
        has_image=False,
        vision_enriched=False,
        image_descriptions={},
        source_sub_query=source_sub_query,
    )


# ============================================================
# Unit tests — boost computation
# ============================================================


def test_intent_boost_procedure_full_match():
    """Procedure query + chunk with primary_intent=procedure + has_procedure=true gets full boost."""
    chunk = _make_chunk(primary_intent="procedure", has_procedure=True)
    boost = _compute_intent_boost(chunk, "procedure")
    assert boost == 0.05 + 0.03


def test_intent_boost_procedure_partial_match():
    """Procedure query + chunk with has_procedure=true but different primary_intent gets only bool boost."""
    chunk = _make_chunk(primary_intent="overview", has_procedure=True)
    boost = _compute_intent_boost(chunk, "procedure")
    assert boost == 0.03


def test_intent_boost_warning_full_match():
    """Warning query + matching warning fields gets +0.05 + 0.05 = 0.10."""
    chunk = _make_chunk(primary_intent="warning", has_warning=True)
    boost = _compute_intent_boost(chunk, "warning")
    assert boost == 0.10


def test_intent_boost_specification_full_match():
    chunk = _make_chunk(primary_intent="specification", has_specification=True)
    boost = _compute_intent_boost(chunk, "specification")
    assert boost == 0.05 + 0.03


def test_intent_boost_no_match():
    """Different intents and no matching booleans -> zero boost."""
    chunk = _make_chunk(primary_intent="overview")
    boost = _compute_intent_boost(chunk, "procedure")
    assert boost == 0.0


def test_intent_boost_comparison_no_boost():
    """Comparison queries get no boost regardless of chunk fields."""
    chunk = _make_chunk(primary_intent="comparison")
    boost = _compute_intent_boost(chunk, "comparison")
    assert boost == 0.0


def test_intent_boost_unknown_intent():
    """Unknown intent returns zero boost."""
    chunk = _make_chunk(primary_intent="procedure", has_procedure=True)
    boost = _compute_intent_boost(chunk, "nonexistent_intent")
    assert boost == 0.0


def test_intent_boost_table_completeness():
    """Every QueryIntent value should be in the boost table."""
    expected = {
        "procedure", "specification", "warning", "troubleshooting",
        "overview", "reference", "comparison", "other",
    }
    assert set(INTENT_BOOST_TABLE.keys()) == expected


def test_chunk_text_for_rerank_with_prefix():
    chunk = _make_chunk(
        text="Step 1: do this. Step 2: do that.",
        contextual_prefix="Setup procedure for the device.",
    )
    text = _build_chunk_text_for_rerank(chunk)
    assert "Setup procedure for the device." in text
    assert "Step 1: do this." in text


def test_chunk_text_for_rerank_no_prefix():
    chunk = _make_chunk(
        text="Some chunk text.",
        contextual_prefix="",
    )
    text = _build_chunk_text_for_rerank(chunk)
    assert text == "Some chunk text."


# ============================================================
# Integration tests
# ============================================================


@pytest.mark.integration
def test_clarification_query_raises():
    """Reranking for a clarification_needed query should raise ValueError."""
    reformulated = ReformulatedQuery(
        type="clarification_needed",
        clarification_question="What do you mean?",
        clarification_reason="Too vague",
        language="en",
    )
    with pytest.raises(ValueError):
        asyncio.run(rerank_chunks(reformulated=reformulated, chunks=[]))


@pytest.mark.integration
def test_empty_chunks_returns_empty():
    reformulated = ReformulatedQuery(
        type="single",
        reformulated_query="test",
        intent="procedure",
        language="en",
    )
    result = asyncio.run(rerank_chunks(reformulated=reformulated, chunks=[]))
    assert result == []


def _have_test_doc() -> bool:
    return bool(TEST_CLIENT_ID and TEST_COPILOT_ID and TEST_DOCUMENT_ID)


@pytest.mark.integration
@pytest.mark.skipif(
    not _have_test_doc(),
    reason="TEST_CLIENT_ID/TEST_COPILOT_ID/TEST_DOCUMENT_ID env vars required",
)
def test_full_pipeline_search_then_rerank():
    """End-to-end: hybrid search returns chunks, rerank improves ordering."""
    from services.retriever.search import hybrid_search

    reformulated = ReformulatedQuery(
        type="single",
        reformulated_query="How do I configure the extender via WPS?",
        intent="procedure",
        language="en",
    )
    raw_chunks = asyncio.run(
        hybrid_search(
            reformulated=reformulated,
            client_id=TEST_CLIENT_ID,
            copilot_id=TEST_COPILOT_ID,
            document_ids=[UUID(TEST_DOCUMENT_ID)],
        )
    )
    assert len(raw_chunks) > 0

    reranked = asyncio.run(rerank_chunks(reformulated=reformulated, chunks=raw_chunks))

    # Reranking should return at most TOP_K chunks
    assert len(reranked) <= 7

    # All chunks should have rerank_score and boosted_score populated
    for c in reranked:
        assert c.rerank_score is not None
        assert c.boosted_score is not None
        assert c.boosted_score >= 0.05  # threshold

    # Chunks should be sorted by boosted_score descending
    for i in range(len(reranked) - 1):
        assert (reranked[i].boosted_score or 0) >= (reranked[i + 1].boosted_score or 0)


@pytest.mark.integration
@pytest.mark.skipif(
    not _have_test_doc(),
    reason="TEST_CLIENT_ID/TEST_COPILOT_ID/TEST_DOCUMENT_ID env vars required",
)
def test_decomposed_query_rerank_per_sub_query():
    """Decomposed query should rerank each sub-query independently."""
    from services.retriever.search import hybrid_search

    reformulated = ReformulatedQuery(
        type="decomposed",
        sub_queries=[
            SubQuery(query="WPS setup procedure", intent="procedure"),
            SubQuery(query="Web browser setup procedure", intent="procedure"),
        ],
        synthesis_instruction="Compare the two methods",
        language="en",
    )
    raw_chunks = asyncio.run(
        hybrid_search(
            reformulated=reformulated,
            client_id=TEST_CLIENT_ID,
            copilot_id=TEST_COPILOT_ID,
            document_ids=[UUID(TEST_DOCUMENT_ID)],
        )
    )
    assert len(raw_chunks) > 0

    reranked = asyncio.run(rerank_chunks(reformulated=reformulated, chunks=raw_chunks))

    # Each chunk should still have its source_sub_query tag
    for c in reranked:
        assert c.source_sub_query in [
            "WPS setup procedure",
            "Web browser setup procedure",
        ]

    # Group by source_sub_query and verify each group has at most 7
    from collections import defaultdict
    by_sub: dict[str, list] = defaultdict(list)
    for c in reranked:
        if c.source_sub_query:
            by_sub[c.source_sub_query].append(c)

    for sub_q, sub_chunks in by_sub.items():
        assert len(sub_chunks) <= 7
