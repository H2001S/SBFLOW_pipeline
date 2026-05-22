"""Tests for context expansion."""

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
from services.retriever.expansion import (
    EXPANSION_INTENTS,
    MAX_CHUNKS_PER_QUERY,
    _build_neighbor_targets,
    _dedupe_and_cap,
    expand_neighbors,
)


TEST_CLIENT_ID = os.getenv("TEST_CLIENT_ID", "")
TEST_COPILOT_ID = os.getenv("TEST_COPILOT_ID", "")
TEST_DOCUMENT_ID = os.getenv("TEST_DOCUMENT_ID", "")


def _make_chunk(
    *,
    chunk_id: str,
    chunk_index: int,
    document_id: UUID | None = None,
    is_neighbor: bool = False,
    boosted_score: float | None = 0.5,
    source_sub_query: str | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=document_id or UUID("12345678-1234-5678-1234-567812345678"),
        document_name="Test",
        chunk_index=chunk_index,
        text=f"Chunk {chunk_index} text",
        contextual_prefix="",
        page_start=1,
        page_end=1,
        section_hierarchy=[],
        has_procedure=True,
        has_warning=False,
        has_specification=False,
        primary_intent="procedure",
        has_table=False,
        has_image=False,
        vision_enriched=False,
        image_descriptions={},
        boosted_score=boosted_score,
        source_sub_query=source_sub_query,
        is_neighbor=is_neighbor,
    )


# ============================================================
# Unit tests
# ============================================================


def test_expansion_intents_are_correct():
    """Only procedure and troubleshooting should trigger expansion."""
    assert EXPANSION_INTENTS == {"procedure", "troubleshooting"}


def test_build_neighbor_targets_basic():
    """For a chunk at index 5, neighbors are 4 and 6."""
    chunks = [_make_chunk(chunk_id="c1", chunk_index=5)]
    targets = _build_neighbor_targets(chunks)
    doc_id = chunks[0].document_id
    assert targets[doc_id] == {4, 6}


def test_build_neighbor_targets_at_zero():
    """For a chunk at index 0, only index 1 is a neighbor (no negative indexes)."""
    chunks = [_make_chunk(chunk_id="c1", chunk_index=0)]
    targets = _build_neighbor_targets(chunks)
    doc_id = chunks[0].document_id
    assert targets[doc_id] == {1}


def test_build_neighbor_targets_excludes_existing():
    """If chunks 5 and 6 are both present, target for chunk 5 is just 4 (not 6)."""
    chunks = [
        _make_chunk(chunk_id="c1", chunk_index=5),
        _make_chunk(chunk_id="c2", chunk_index=6),
    ]
    targets = _build_neighbor_targets(chunks)
    doc_id = chunks[0].document_id
    # Chunk 5 wants 4 and 6, but 6 is already present
    # Chunk 6 wants 5 and 7, but 5 is already present
    assert targets[doc_id] == {4, 7}


def test_build_neighbor_targets_multiple_documents():
    """Neighbors are per-document."""
    doc1 = UUID("11111111-1111-1111-1111-111111111111")
    doc2 = UUID("22222222-2222-2222-2222-222222222222")
    chunks = [
        _make_chunk(chunk_id="c1", chunk_index=5, document_id=doc1),
        _make_chunk(chunk_id="c2", chunk_index=10, document_id=doc2),
    ]
    targets = _build_neighbor_targets(chunks)
    assert targets[doc1] == {4, 6}
    assert targets[doc2] == {9, 11}


def test_dedupe_basic():
    """Primary chunks before neighbors, no duplicates."""
    primaries = [
        _make_chunk(chunk_id="c1", chunk_index=5, boosted_score=0.9),
        _make_chunk(chunk_id="c2", chunk_index=10, boosted_score=0.7),
    ]
    neighbors = [
        _make_chunk(chunk_id="c3", chunk_index=4, is_neighbor=True),
        _make_chunk(chunk_id="c4", chunk_index=6, is_neighbor=True),
    ]
    result = _dedupe_and_cap(primaries, neighbors, max_total=15)
    assert len(result) == 4
    assert result[0].chunk_id == "c1"
    assert result[1].chunk_id == "c2"
    # Neighbors come after, sorted by chunk_index
    assert result[2].chunk_id == "c3"
    assert result[3].chunk_id == "c4"


def test_dedupe_neighbor_already_in_primary():
    """If a neighbor has the same chunk_id as a primary, primary wins."""
    primaries = [
        _make_chunk(chunk_id="c1", chunk_index=5, is_neighbor=False, boosted_score=0.9),
    ]
    neighbors = [
        _make_chunk(chunk_id="c1", chunk_index=5, is_neighbor=True),
        _make_chunk(chunk_id="c2", chunk_index=4, is_neighbor=True),
    ]
    result = _dedupe_and_cap(primaries, neighbors, max_total=15)
    assert len(result) == 2
    # The c1 in result should be the primary version (is_neighbor=False)
    c1 = next(c for c in result if c.chunk_id == "c1")
    assert c1.is_neighbor is False


def test_cap_drops_neighbors_first():
    """When over the cap, neighbors get dropped, primaries always stay."""
    primaries = [
        _make_chunk(chunk_id=f"p{i}", chunk_index=i, boosted_score=float(i) / 10)
        for i in range(10)
    ]
    neighbors = [
        _make_chunk(chunk_id=f"n{i}", chunk_index=20 + i, is_neighbor=True)
        for i in range(8)
    ]
    # Total: 10 primaries + 8 neighbors = 18, cap = 15
    # Expected: keep all 10 primaries, take 5 neighbors, drop 3 neighbors
    result = _dedupe_and_cap(primaries, neighbors, max_total=15)
    assert len(result) == 15
    chunk_ids = {c.chunk_id for c in result}
    # All primaries present
    for i in range(10):
        assert f"p{i}" in chunk_ids
    # First 5 neighbors present, last 3 dropped
    for i in range(5):
        assert f"n{i}" in chunk_ids
    for i in range(5, 8):
        assert f"n{i}" not in chunk_ids


def test_cap_with_primaries_at_exactly_cap():
    """When primaries == cap, no neighbors are kept."""
    primaries = [
        _make_chunk(chunk_id=f"p{i}", chunk_index=i, boosted_score=0.5)
        for i in range(15)
    ]
    neighbors = [
        _make_chunk(chunk_id=f"n{i}", chunk_index=20 + i, is_neighbor=True)
        for i in range(5)
    ]
    result = _dedupe_and_cap(primaries, neighbors, max_total=15)
    assert len(result) == 15
    chunk_ids = {c.chunk_id for c in result}
    for i in range(15):
        assert f"p{i}" in chunk_ids
    # No neighbors should be in the result
    assert not any(c.is_neighbor for c in result)


def test_cap_with_too_many_primaries_truncates_lowest():
    """Edge case: if primaries alone exceed cap, truncate by lowest score."""
    primaries = [
        _make_chunk(chunk_id=f"p{i}", chunk_index=i, boosted_score=float(i) / 20)
        for i in range(20)
    ]
    neighbors = [
        _make_chunk(chunk_id=f"n{i}", chunk_index=30 + i, is_neighbor=True)
        for i in range(5)
    ]
    # 20 primaries, cap = 15. Keep top-15 by score, drop lowest 5 primaries, drop ALL neighbors.
    result = _dedupe_and_cap(primaries, neighbors, max_total=15)
    assert len(result) == 15
    chunk_ids = {c.chunk_id for c in result}
    # The 5 lowest-scored primaries should be dropped: p0, p1, p2, p3, p4
    for i in range(5):
        assert f"p{i}" not in chunk_ids
    # The 15 highest-scored primaries should be present: p5 through p19
    for i in range(5, 20):
        assert f"p{i}" in chunk_ids
    # No neighbors
    assert not any(c.is_neighbor for c in result)


# ============================================================
# Async unit tests (no external deps)
# ============================================================


def test_clarification_query_raises():
    reformulated = ReformulatedQuery(
        type="clarification_needed",
        clarification_question="?",
        clarification_reason="vague",
        language="en",
    )
    with pytest.raises(ValueError):
        asyncio.run(expand_neighbors(reformulated=reformulated, chunks=[]))


def test_empty_chunks_returns_empty():
    reformulated = ReformulatedQuery(
        type="single",
        reformulated_query="test",
        intent="procedure",
        language="en",
    )
    result = asyncio.run(expand_neighbors(reformulated=reformulated, chunks=[]))
    assert result == []


def test_non_procedural_intent_skips_expansion():
    """Specification intent should not trigger expansion (no Supabase call)."""
    reformulated = ReformulatedQuery(
        type="single",
        reformulated_query="What is the max temperature?",
        intent="specification",
        language="en",
    )
    chunks = [
        _make_chunk(chunk_id="c1", chunk_index=5),
        _make_chunk(chunk_id="c2", chunk_index=10),
    ]
    result = asyncio.run(expand_neighbors(reformulated=reformulated, chunks=chunks))
    # No expansion happened — same chunks returned
    assert len(result) == 2
    assert all(not c.is_neighbor for c in result)


# ============================================================
# Integration tests
# ============================================================


def _have_test_doc() -> bool:
    return bool(TEST_CLIENT_ID and TEST_COPILOT_ID and TEST_DOCUMENT_ID)


@pytest.mark.integration
@pytest.mark.skipif(
    not _have_test_doc(),
    reason="TEST_CLIENT_ID/TEST_COPILOT_ID/TEST_DOCUMENT_ID env vars required",
)
def test_full_pipeline_search_rerank_expand():
    """End-to-end: search -> rerank -> expand. For procedural query, neighbors should be added."""
    from services.retriever.search import hybrid_search
    from services.retriever.reranking import rerank_chunks

    reformulated = ReformulatedQuery(
        type="single",
        reformulated_query="How do I configure the extender via WPS?",
        intent="procedure",
        language="en",
    )
    raw = asyncio.run(
        hybrid_search(
            reformulated=reformulated,
            client_id=TEST_CLIENT_ID,
            copilot_id=TEST_COPILOT_ID,
            document_ids=[UUID(TEST_DOCUMENT_ID)],
        )
    )
    reranked = asyncio.run(rerank_chunks(reformulated=reformulated, chunks=raw))
    expanded = asyncio.run(expand_neighbors(reformulated=reformulated, chunks=reranked))

    # Expansion should have run (intent=procedure)
    assert len(expanded) >= len(reranked), "Expansion should add neighbors, not remove chunks"

    # Total should not exceed cap
    assert len(expanded) <= MAX_CHUNKS_PER_QUERY

    # Some chunks should be marked as neighbors (assuming the document has more
    # than one chunk and the top-reranked chunks have neighbors that aren't already
    # in the top set)
    neighbor_count = sum(1 for c in expanded if c.is_neighbor)
    primary_count = sum(1 for c in expanded if not c.is_neighbor)
    assert primary_count >= 1
    # neighbor_count may legitimately be 0 if the top chunks are already adjacent.
    # But typically we expect some neighbors.
    print(f"Primaries: {primary_count}, Neighbors: {neighbor_count}")


@pytest.mark.integration
@pytest.mark.skipif(
    not _have_test_doc(),
    reason="TEST_CLIENT_ID/TEST_COPILOT_ID/TEST_DOCUMENT_ID env vars required",
)
def test_specification_query_no_expansion():
    """A specification query should not add neighbors."""
    from services.retriever.search import hybrid_search
    from services.retriever.reranking import rerank_chunks

    reformulated = ReformulatedQuery(
        type="single",
        reformulated_query="What is the maximum operating temperature?",
        intent="specification",
        language="en",
    )
    raw = asyncio.run(
        hybrid_search(
            reformulated=reformulated,
            client_id=TEST_CLIENT_ID,
            copilot_id=TEST_COPILOT_ID,
            document_ids=[UUID(TEST_DOCUMENT_ID)],
        )
    )
    reranked = asyncio.run(rerank_chunks(reformulated=reformulated, chunks=raw))
    expanded = asyncio.run(expand_neighbors(reformulated=reformulated, chunks=reranked))

    # No expansion — count should match exactly
    assert len(expanded) == len(reranked)
    assert all(not c.is_neighbor for c in expanded)
