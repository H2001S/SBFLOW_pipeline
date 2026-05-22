"""Tests for answer generation."""

from __future__ import annotations

import asyncio
import os
from uuid import UUID, uuid4

import pytest

from models.conversation import ConversationHistory
from models.retrieval import (
    AssembledContext,
    GeneratedAnswer,
    ReformulatedQuery,
    RetrievedChunk,
)
from services.retriever.generation import (
    CITATION_PATTERN,
    _parse_citations_from_answer,
    generate_answer,
)


TEST_CLIENT_ID = os.getenv("TEST_CLIENT_ID", "")
TEST_COPILOT_ID = os.getenv("TEST_COPILOT_ID", "")
TEST_DOCUMENT_ID = os.getenv("TEST_DOCUMENT_ID", "")


def _make_chunk(chunk_id: str = "c1", chunk_index: int = 0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=UUID("12345678-1234-5678-1234-567812345678"),
        document_name="Test Document",
        chunk_index=chunk_index,
        text="Sample text",
        contextual_prefix="",
        page_start=10,
        page_end=10,
        section_hierarchy=["Setup", "WPS"],
        has_procedure=False,
        has_warning=False,
        has_specification=False,
        primary_intent="other",
        has_table=False,
        has_image=False,
        vision_enriched=False,
        image_descriptions={},
    )


# ============================================================
# Unit tests — citation parsing
# ============================================================


def test_citation_pattern_matches_basic():
    matches = list(CITATION_PATTERN.finditer("Press the WPS button [3] and wait."))
    assert len(matches) == 1
    assert matches[0].group(1) == "3"


def test_citation_pattern_matches_compound_comma():
    matches = list(CITATION_PATTERN.finditer("This is supported by [1,3,5]."))
    assert len(matches) == 1
    assert matches[0].group(1) == "1,3,5"


def test_citation_pattern_matches_compound_with_spaces():
    matches = list(CITATION_PATTERN.finditer("See [1, 2, 3]."))
    assert len(matches) == 1
    assert matches[0].group(1) == "1, 2, 3"


def test_citation_pattern_matches_adjacent_brackets():
    matches = list(CITATION_PATTERN.finditer("Cited as [1][3]."))
    assert len(matches) == 2
    assert matches[0].group(1) == "1"
    assert matches[1].group(1) == "3"


def test_parse_citations_basic():
    chunk_id_map = {
        "1": _make_chunk("chunk_a"),
        "2": _make_chunk("chunk_b"),
        "3": _make_chunk("chunk_c"),
    }
    answer = "Press the WPS button [1] then wait for the LED [3]."
    citations, used = _parse_citations_from_answer(answer, chunk_id_map)
    assert len(citations) == 2
    assert used == ["chunk_a", "chunk_c"]


def test_parse_citations_dedupes():
    chunk_id_map = {"1": _make_chunk("chunk_a")}
    answer = "Press button [1]. Then [1] again. And finally [1]."
    citations, used = _parse_citations_from_answer(answer, chunk_id_map)
    assert len(citations) == 1
    assert used == ["chunk_a"]


def test_parse_citations_compound():
    chunk_id_map = {
        "1": _make_chunk("chunk_a"),
        "2": _make_chunk("chunk_b"),
        "3": _make_chunk("chunk_c"),
    }
    answer = "Multiple sources confirm [1, 2, 3]."
    citations, used = _parse_citations_from_answer(answer, chunk_id_map)
    assert len(citations) == 3
    assert used == ["chunk_a", "chunk_b", "chunk_c"]


def test_parse_citations_invalid_id_stripped():
    """If [99] is cited but chunk 99 doesn't exist, it's stripped silently."""
    chunk_id_map = {"1": _make_chunk("chunk_a")}
    answer = "Real citation [1] and bogus citation [99]."
    citations, used = _parse_citations_from_answer(answer, chunk_id_map)
    assert len(citations) == 1
    assert used == ["chunk_a"]


def test_parse_citations_no_citations():
    chunk_id_map = {"1": _make_chunk("chunk_a")}
    answer = "I couldn't find this in the documentation."
    citations, used = _parse_citations_from_answer(answer, chunk_id_map)
    assert citations == []
    assert used == []


def test_parse_citations_preserves_order():
    """Citations should appear in the order they're first cited in the answer."""
    chunk_id_map = {
        "1": _make_chunk("chunk_a"),
        "2": _make_chunk("chunk_b"),
        "3": _make_chunk("chunk_c"),
    }
    answer = "First [3], then [1], then [2]."
    citations, used = _parse_citations_from_answer(answer, chunk_id_map)
    assert used == ["chunk_c", "chunk_a", "chunk_b"]


def test_parse_citations_metadata_populated():
    chunk_id_map = {"1": _make_chunk("chunk_a")}
    answer = "Press [1]."
    citations, _used = _parse_citations_from_answer(answer, chunk_id_map)
    assert len(citations) == 1
    cit = citations[0]
    assert cit.chunk_id == "chunk_a"
    assert cit.document_name == "Test Document"
    assert cit.page == 10
    assert cit.section == "Setup > WPS"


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
def test_full_pipeline_to_generation():
    """End-to-end: search -> rerank -> expand -> assemble -> generate."""
    from services.retriever.search import hybrid_search
    from services.retriever.reranking import rerank_chunks
    from services.retriever.expansion import expand_neighbors
    from services.retriever.assembly import assemble_context

    reformulated = ReformulatedQuery(
        type="single",
        reformulated_query="How do I configure the extender via WPS button?",
        intent="procedure",
        language="en",
    )
    history = ConversationHistory(conversation_id=uuid4(), messages=[], truncated=False)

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
    context = assemble_context(
        original_query="How do I configure the extender via WPS button?",
        reformulated=reformulated,
        history=history,
        chunks=expanded,
        document_ids=[UUID(TEST_DOCUMENT_ID)],
    )
    answer = asyncio.run(generate_answer(context))

    assert isinstance(answer, GeneratedAnswer)
    assert answer.answer
    assert len(answer.answer) > 50  # non-trivial answer

    # Should have at least one citation for a procedural question with chunks
    assert len(answer.citations) > 0
    assert len(answer.used_chunk_ids) > 0

    # All cited chunks must exist in chunk_id_map
    cited_chunk_ids = set(answer.used_chunk_ids)
    available_chunk_ids = {c.chunk_id for c in context.chunk_id_map.values()}
    assert cited_chunk_ids.issubset(available_chunk_ids)

    # Print for visual inspection
    print(f"\n=== ANSWER ===\n{answer.answer}\n")
    print(f"=== CITATIONS ({len(answer.citations)}) ===")
    for cit in answer.citations:
        print(f"  - {cit.document_name}, page {cit.page}, section: {cit.section}")
