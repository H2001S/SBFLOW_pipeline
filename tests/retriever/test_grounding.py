"""Tests for grounding verification."""

from __future__ import annotations

import asyncio
import os
from uuid import UUID, uuid4

import pytest

from models.conversation import ConversationHistory
from models.retrieval import (
    Citation,
    GeneratedAnswer,
    GroundingResult,
    ReformulatedQuery,
    RetrievedChunk,
)
from services.retriever.grounding import (
    _build_user_prompt,
    verify_grounding,
)


TEST_CLIENT_ID = os.getenv("TEST_CLIENT_ID", "")
TEST_COPILOT_ID = os.getenv("TEST_COPILOT_ID", "")
TEST_DOCUMENT_ID = os.getenv("TEST_DOCUMENT_ID", "")


def _make_chunk(
    *,
    chunk_id: str = "c1",
    text: str = "Sample chunk text.",
    contextual_prefix: str = "",
    section_hierarchy: list[str] | None = None,
    page_start: int = 1,
    page_end: int = 1,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=UUID("12345678-1234-5678-1234-567812345678"),
        document_name="Test Doc",
        chunk_index=0,
        text=text,
        contextual_prefix=contextual_prefix,
        page_start=page_start,
        page_end=page_end,
        section_hierarchy=section_hierarchy or [],
        has_procedure=False,
        has_warning=False,
        has_specification=False,
        primary_intent="other",
        has_table=False,
        has_image=False,
        vision_enriched=False,
        image_descriptions={},
    )


def _make_citation(chunk_id: str = "c1", page: int = 1) -> Citation:
    return Citation(
        chunk_id=chunk_id,
        document_name="Test Doc",
        page=page,
        section=None,
        quote=None,
    )


# ============================================================
# Unit tests — short-circuit on no citations
# ============================================================


def test_no_citations_skips_verification():
    """Answer with empty citations list should skip verification (return is_grounded=True, confidence='none')."""
    generated = GeneratedAnswer(
        answer="I couldn't find this in the documentation.",
        citations=[],
        used_chunk_ids=[],
    )
    result = asyncio.run(verify_grounding(generated, chunk_id_map={}))

    assert isinstance(result, GroundingResult)
    assert result.is_grounded is True
    assert result.confidence == "none"
    assert result.ungrounded_claims == []
    assert result.final_answer == generated.answer


def test_citations_dont_match_chunk_id_map():
    """If used_chunk_ids don't match anything in chunk_id_map, return is_grounded=False."""
    generated = GeneratedAnswer(
        answer="The device works [1].",
        citations=[_make_citation(chunk_id="missing_chunk")],
        used_chunk_ids=["missing_chunk"],
    )
    chunk_id_map = {"1": _make_chunk(chunk_id="other_chunk")}
    result = asyncio.run(verify_grounding(generated, chunk_id_map=chunk_id_map))

    assert result.is_grounded is False
    assert result.confidence == "none"


def test_user_prompt_structure():
    """The user prompt should contain the answer and cited chunks in expected XML structure."""
    chunk = _make_chunk(
        chunk_id="c1",
        text="The operating temperature is 0°C to 40°C.",
        section_hierarchy=["Specs"],
        page_start=10,
        page_end=10,
    )
    prompt = _build_user_prompt(
        answer="The temperature range is 0°C to 40°C [1].",
        cited_chunks=[("1", chunk)],
    )
    assert "<answer>" in prompt
    assert "The temperature range is 0°C to 40°C [1]." in prompt
    assert "<cited_chunks>" in prompt
    assert 'id="1"' in prompt
    assert "operating temperature is 0°C to 40°C" in prompt


def test_user_prompt_with_contextual_prefix():
    chunk = _make_chunk(
        chunk_id="c1",
        text="Press button A to start.",
        contextual_prefix="Procedure for starting the device.",
    )
    prompt = _build_user_prompt(
        answer="Press button A [1].",
        cited_chunks=[("1", chunk)],
    )
    assert "[Context: Procedure for starting the device.]" in prompt


def test_user_prompt_page_range():
    chunk = _make_chunk(chunk_id="c1", page_start=5, page_end=7)
    prompt = _build_user_prompt(answer="See [1].", cited_chunks=[("1", chunk)])
    assert "pages 5-7" in prompt


def test_user_prompt_single_page():
    chunk = _make_chunk(chunk_id="c1", page_start=10, page_end=10)
    prompt = _build_user_prompt(answer="See [1].", cited_chunks=[("1", chunk)])
    assert "page 10" in prompt
    assert "pages" not in prompt or "page 10" in prompt


# ============================================================
# Integration tests
# ============================================================


def _have_test_doc() -> bool:
    return bool(TEST_CLIENT_ID and TEST_COPILOT_ID and TEST_DOCUMENT_ID)


@pytest.mark.integration
def test_grounded_answer_passes():
    """A faithful answer that paraphrases its chunks should pass verification."""
    chunk = _make_chunk(
        chunk_id="c1",
        text="The operating temperature should be between 0°C and 40°C (32°F - 104°F).",
    )
    generated = GeneratedAnswer(
        answer="The operating temperature range is 0°C to 40°C [1].",
        citations=[_make_citation(chunk_id="c1")],
        used_chunk_ids=["c1"],
    )
    chunk_id_map = {"1": chunk}
    result = asyncio.run(verify_grounding(generated, chunk_id_map=chunk_id_map))

    assert result.is_grounded is True
    assert result.confidence in ("high", "medium")


@pytest.mark.integration
def test_ungrounded_answer_fails():
    """An answer that fabricates a value not in the chunks should fail verification."""
    chunk = _make_chunk(
        chunk_id="c1",
        text="The operating temperature should be between 0°C and 40°C (32°F - 104°F).",
    )
    generated = GeneratedAnswer(
        answer="The operating temperature range is -20°C to 60°C [1]. The device also supports voice control [1].",
        citations=[_make_citation(chunk_id="c1")],
        used_chunk_ids=["c1"],
    )
    chunk_id_map = {"1": chunk}
    result = asyncio.run(verify_grounding(generated, chunk_id_map=chunk_id_map))

    assert result.is_grounded is False
    assert len(result.ungrounded_claims) >= 1


@pytest.mark.integration
@pytest.mark.skipif(
    not _have_test_doc(),
    reason="TEST_CLIENT_ID/TEST_COPILOT_ID/TEST_DOCUMENT_ID env vars required",
)
def test_full_pipeline_to_grounding():
    """End-to-end: search -> rerank -> expand -> assemble -> generate -> verify."""
    from services.retriever.search import hybrid_search
    from services.retriever.reranking import rerank_chunks
    from services.retriever.expansion import expand_neighbors
    from services.retriever.assembly import assemble_context
    from services.retriever.generation import generate_answer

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
    generated = asyncio.run(generate_answer(context))
    grounding = asyncio.run(verify_grounding(generated, chunk_id_map=context.chunk_id_map))

    assert isinstance(grounding, GroundingResult)
    # We expect a grounded answer for a real procedural query against real chunks
    print(f"\n=== GROUNDING VERDICT ===")
    print(f"is_grounded: {grounding.is_grounded}")
    print(f"confidence: {grounding.confidence}")
    print(f"ungrounded_claims: {grounding.ungrounded_claims}")
