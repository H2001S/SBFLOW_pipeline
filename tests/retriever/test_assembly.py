"""Tests for context assembly."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from uuid import UUID, uuid4

import pytest

from models.conversation import ConversationHistory, Message
from models.retrieval import (
    AssembledContext,
    ReformulatedQuery,
    RetrievedChunk,
    SubQuery,
)
from services.retriever.assembly import (
    _estimate_tokens,
    _format_chunk,
    _format_chunks_block_decomposed,
    _format_chunks_block_single,
    _format_history_block,
    _format_query_block,
    _format_synthesis_block,
    assemble_context,
)


TEST_CLIENT_ID = os.getenv("TEST_CLIENT_ID", "")
TEST_COPILOT_ID = os.getenv("TEST_COPILOT_ID", "")
TEST_DOCUMENT_ID = os.getenv("TEST_DOCUMENT_ID", "")


def _make_chunk(
    *,
    chunk_id: str = "c1",
    document_id: UUID | None = None,
    chunk_index: int = 0,
    text: str = "Sample text.",
    contextual_prefix: str = "",
    section_hierarchy: list[str] | None = None,
    page_start: int = 1,
    page_end: int = 1,
    is_neighbor: bool = False,
    source_sub_query: str | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=document_id or UUID("12345678-1234-5678-1234-567812345678"),
        document_name="Test",
        chunk_index=chunk_index,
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
        is_neighbor=is_neighbor,
        source_sub_query=source_sub_query,
    )


def _make_message(role: str, content: str) -> Message:
    return Message(
        message_id=uuid4(),
        conversation_id=uuid4(),
        role=role,
        content=content,
        created_at=datetime.now(timezone.utc),
    )


# ============================================================
# Unit tests — formatters
# ============================================================


def test_estimate_tokens():
    assert _estimate_tokens("") == 0
    assert _estimate_tokens("abcd") == 1
    assert _estimate_tokens("a" * 4000) == 1000


def test_format_chunk_primary_with_metadata():
    chunk = _make_chunk(
        text="Step 1: Press the WPS button.",
        contextual_prefix="Section about WPS setup.",
        section_hierarchy=["Setup", "WPS Method"],
        page_start=12,
        page_end=13,
    )
    result = _format_chunk(chunk, "1", "TP-Link Manual")
    assert 'id="1"' in result
    assert 'type="primary"' in result
    assert 'document="TP-Link Manual"' in result
    assert 'section="Setup > WPS Method"' in result
    assert 'pages 12-13' in result
    assert "[Context: Section about WPS setup.]" in result
    assert "Step 1: Press the WPS button." in result


def test_format_chunk_neighbor():
    chunk = _make_chunk(is_neighbor=True)
    result = _format_chunk(chunk, "5", "Test Doc")
    assert 'type="supporting"' in result


def test_format_chunk_single_page():
    chunk = _make_chunk(page_start=7, page_end=7)
    result = _format_chunk(chunk, "1", "Doc")
    assert "page 7" in result
    assert "pages" not in result


def test_format_chunk_no_section_hierarchy():
    chunk = _make_chunk(section_hierarchy=[])
    result = _format_chunk(chunk, "1", "Doc")
    assert "section=" not in result
    assert "page 1" in result


def test_format_chunk_no_contextual_prefix():
    chunk = _make_chunk(contextual_prefix="")
    result = _format_chunk(chunk, "1", "Doc")
    assert "[Context:" not in result


def test_format_history_block_empty():
    history = ConversationHistory(conversation_id=uuid4(), messages=[], truncated=False)
    assert _format_history_block(history) == ""


def test_format_history_block_with_messages():
    history = ConversationHistory(
        conversation_id=uuid4(),
        messages=[
            _make_message("user", "What is WPS?"),
            _make_message("assistant", "WPS is Wi-Fi Protected Setup."),
        ],
        truncated=False,
    )
    result = _format_history_block(history)
    assert "<conversation_history>" in result
    assert "<user>What is WPS?</user>" in result
    assert "<assistant>WPS is Wi-Fi Protected Setup.</assistant>" in result


def test_format_history_block_truncated():
    history = ConversationHistory(
        conversation_id=uuid4(),
        messages=[_make_message("user", "Hi")],
        truncated=True,
    )
    result = _format_history_block(history)
    assert "(older messages truncated)" in result


def test_format_query_block():
    result = _format_query_block("How do I configure WPS?", "en")
    assert 'language="en"' in result
    assert "How do I configure WPS?" in result


def test_format_synthesis_block_single_returns_empty():
    reformulated = ReformulatedQuery(
        type="single",
        reformulated_query="x",
        intent="procedure",
        language="en",
    )
    assert _format_synthesis_block(reformulated) == ""


def test_format_synthesis_block_decomposed():
    reformulated = ReformulatedQuery(
        type="decomposed",
        sub_queries=[SubQuery(query="A", intent="procedure")],
        synthesis_instruction="Compare A with B.",
        language="en",
    )
    result = _format_synthesis_block(reformulated)
    assert "Compare A with B." in result
    assert "<synthesis_instruction>" in result


# ============================================================
# Unit tests — chunk block builders
# ============================================================


def test_format_chunks_block_single():
    chunks = [
        _make_chunk(chunk_id="c1", text="First chunk."),
        _make_chunk(chunk_id="c2", text="Second chunk."),
    ]
    summaries = {
        chunks[0].document_id: {"name": "Test Doc", "short_description": "About testing"},
    }
    formatted, chunk_id_map = _format_chunks_block_single(chunks, summaries)
    assert "First chunk." in formatted
    assert "Second chunk." in formatted
    assert 'id="1"' in formatted
    assert 'id="2"' in formatted
    assert chunk_id_map["1"].chunk_id == "c1"
    assert chunk_id_map["2"].chunk_id == "c2"


def test_format_chunks_block_empty():
    formatted, chunk_id_map = _format_chunks_block_single([], {})
    assert "(no chunks retrieved)" in formatted
    assert chunk_id_map == {}


def test_format_chunks_block_decomposed_groups_by_sub_query():
    reformulated = ReformulatedQuery(
        type="decomposed",
        sub_queries=[
            SubQuery(query="WPS setup", intent="procedure"),
            SubQuery(query="Web setup", intent="procedure"),
        ],
        synthesis_instruction="Compare them.",
        language="en",
    )
    chunks = [
        _make_chunk(chunk_id="c1", text="WPS chunk", source_sub_query="WPS setup"),
        _make_chunk(chunk_id="c2", text="Web chunk", source_sub_query="Web setup"),
        _make_chunk(chunk_id="c3", text="WPS chunk 2", source_sub_query="WPS setup"),
    ]
    summaries = {chunks[0].document_id: {"name": "Doc", "short_description": ""}}
    formatted, chunk_id_map = _format_chunks_block_decomposed(reformulated, chunks, summaries)
    assert '<sub_query text="WPS setup"' in formatted
    assert '<sub_query text="Web setup"' in formatted
    # All 3 chunks should have citation IDs
    assert len(chunk_id_map) == 3
    assert "1" in chunk_id_map
    assert "2" in chunk_id_map
    assert "3" in chunk_id_map


# ============================================================
# Integration tests — full pipeline up to assembly
# ============================================================


def _have_test_doc() -> bool:
    return bool(TEST_CLIENT_ID and TEST_COPILOT_ID and TEST_DOCUMENT_ID)


@pytest.mark.integration
@pytest.mark.skipif(
    not _have_test_doc(),
    reason="TEST_CLIENT_ID/TEST_COPILOT_ID/TEST_DOCUMENT_ID env vars required",
)
def test_full_pipeline_to_assembly():
    """End-to-end: search -> rerank -> expand -> assemble."""
    import asyncio
    from services.retriever.search import hybrid_search
    from services.retriever.reranking import rerank_chunks
    from services.retriever.expansion import expand_neighbors

    reformulated = ReformulatedQuery(
        type="single",
        reformulated_query="How do I configure the extender via WPS?",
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
        original_query="How do I configure the extender via WPS?",
        reformulated=reformulated,
        history=history,
        chunks=expanded,
        document_ids=[UUID(TEST_DOCUMENT_ID)],
    )

    assert isinstance(context, AssembledContext)
    assert context.system_prompt
    assert context.user_prompt
    assert len(context.chunk_id_map) > 0
    assert context.estimated_tokens > 0

    # System prompt should mention grounding rules
    assert "ONLY" in context.system_prompt
    assert "[N]" in context.system_prompt or "[1]" in context.system_prompt

    # User prompt should include chunks block
    assert "<chunks>" in context.user_prompt
    assert "<user_query" in context.user_prompt

    # Print for visual inspection
    print(f"\nEstimated tokens: {context.estimated_tokens}")
    print(f"Chunk count in map: {len(context.chunk_id_map)}")
    print(f"Sample chunk IDs: {list(context.chunk_id_map.keys())[:5]}")


def test_clarification_query_raises():
    reformulated = ReformulatedQuery(
        type="clarification_needed",
        clarification_question="?",
        clarification_reason="vague",
        language="en",
    )
    history = ConversationHistory(conversation_id=uuid4(), messages=[], truncated=False)
    with pytest.raises(ValueError):
        assemble_context(
            original_query="?",
            reformulated=reformulated,
            history=history,
            chunks=[],
            document_ids=[],
        )
