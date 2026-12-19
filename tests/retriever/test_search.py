"""Tests for hybrid search."""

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
from services.retriever.search import (
    _build_filter,
    _payload_to_chunk,
    hybrid_search,
)


# Environment-driven test data (from existing ingested TP-Link document)
TEST_CLIENT_ID = os.getenv("TEST_CLIENT_ID", "")
TEST_COPILOT_ID = os.getenv("TEST_COPILOT_ID", "")
TEST_DOCUMENT_ID = os.getenv("TEST_DOCUMENT_ID", "")


# ============================================================
# Unit tests (no external dependencies)
# ============================================================


def test_build_filter_basic():
    """client_id plus a document_id match. Copilot scoping is implicit in the
    per-copilot collection, so it is no longer a filter condition."""
    f = _build_filter(
        client_id="acme",
        document_ids=[UUID("12345678-1234-5678-1234-567812345678")],
    )
    assert f.must is not None
    assert len(f.must) == 2
    assert f.must[0].key == "client_id"
    assert f.must[1].key == "document_id"


def test_build_filter_empty_document_ids():
    """When document_ids is empty, only the client condition is added."""
    f = _build_filter(
        client_id="acme",
        document_ids=[],
    )
    assert f.must is not None
    assert len(f.must) == 1
    assert f.must[0].key == "client_id"


def test_payload_to_chunk_basic():
    payload = {
        "chunk_id": "chunk_001",
        "document_id": "12345678-1234-5678-1234-567812345678",
        "document_name": "Test Document",
        "chunk_index": 5,
        "text": "Sample chunk text.",
        "contextual_prefix": "Document context",
        "page_start": 3,
        "page_end": 4,
        "section_hierarchy": "Chapter 1 > Section A > Subsection",
        "has_procedure": True,
        "has_warning": False,
        "has_specification": False,
        "primary_intent": "procedure",
        "has_table": False,
        "has_image": False,
        "vision_enriched": False,
        "images": [],
    }
    chunk = _payload_to_chunk(payload, rrf_score=0.5)
    assert isinstance(chunk, RetrievedChunk)
    assert chunk.chunk_id == "chunk_001"
    assert chunk.chunk_index == 5
    assert chunk.section_hierarchy == ["Chapter 1", "Section A", "Subsection"]
    assert chunk.has_procedure is True
    assert chunk.rrf_score == 0.5


def test_payload_to_chunk_with_images():
    payload = {
        "chunk_id": "chunk_002",
        "document_id": "12345678-1234-5678-1234-567812345678",
        "document_name": "Test",
        "chunk_index": 0,
        "text": "Text",
        "contextual_prefix": "",
        "page_start": 1,
        "page_end": 1,
        "section_hierarchy": "",
        "primary_intent": "other",
        "images": [
            {"image_url": "path/to/img1.png", "vision_content": "A diagram showing X"},
            {"image_url": "path/to/img2.png", "vision_content": "A photo of Y"},
        ],
    }
    chunk = _payload_to_chunk(payload, rrf_score=0.3)
    assert chunk.image_descriptions == {
        "path/to/img1.png": "A diagram showing X",
        "path/to/img2.png": "A photo of Y",
    }


def test_payload_to_chunk_empty_section_hierarchy():
    payload = {
        "chunk_id": "chunk_003",
        "document_id": "12345678-1234-5678-1234-567812345678",
        "document_name": "Test",
        "chunk_index": 0,
        "text": "Text",
        "contextual_prefix": "",
        "page_start": 1,
        "page_end": 1,
        "section_hierarchy": "",
        "primary_intent": "other",
    }
    chunk = _payload_to_chunk(payload, rrf_score=0.0)
    assert chunk.section_hierarchy == []


# ============================================================
# Integration tests — hit Qdrant + Cohere
# ============================================================


def _have_test_doc() -> bool:
    return bool(TEST_CLIENT_ID and TEST_COPILOT_ID and TEST_DOCUMENT_ID)


@pytest.mark.integration
def test_clarification_query_raises():
    """Searching with a clarification_needed query should raise ValueError."""
    reformulated = ReformulatedQuery(
        type="clarification_needed",
        clarification_question="What do you mean?",
        clarification_reason="Too vague",
        language="en",
    )
    with pytest.raises(ValueError):
        asyncio.run(
            hybrid_search(
                reformulated=reformulated,
                client_id="any",
                copilot_id="any",
                document_ids=[uuid4()],
            )
        )


@pytest.mark.integration
def test_empty_document_ids_returns_empty():
    """When document_ids is empty, search returns empty list immediately."""
    reformulated = ReformulatedQuery(
        type="single",
        reformulated_query="how do I install",
        intent="procedure",
        language="en",
    )
    result = asyncio.run(
        hybrid_search(
            reformulated=reformulated,
            client_id="any",
            copilot_id="any",
            document_ids=[],
        )
    )
    assert result == []


@pytest.mark.integration
@pytest.mark.skipif(
    not _have_test_doc(),
    reason="TEST_CLIENT_ID/TEST_COPILOT_ID/TEST_DOCUMENT_ID env vars required",
)
def test_single_query_returns_chunks():
    """A real query against the ingested TP-Link document should return chunks."""
    reformulated = ReformulatedQuery(
        type="single",
        reformulated_query="How do I configure the extender via WPS?",
        intent="procedure",
        language="en",
    )
    result = asyncio.run(
        hybrid_search(
            reformulated=reformulated,
            client_id=TEST_CLIENT_ID,
            copilot_id=TEST_COPILOT_ID,
            document_ids=[UUID(TEST_DOCUMENT_ID)],
        )
    )
    assert len(result) > 0, "Expected at least one chunk for a relevant query"
    assert all(isinstance(c, RetrievedChunk) for c in result)
    # All returned chunks should be from the routed document
    for chunk in result:
        assert str(chunk.document_id) == TEST_DOCUMENT_ID


@pytest.mark.integration
@pytest.mark.skipif(
    not _have_test_doc(),
    reason="TEST_CLIENT_ID/TEST_COPILOT_ID/TEST_DOCUMENT_ID env vars required",
)
def test_decomposed_query_tags_source():
    """Decomposed queries return chunks tagged with source_sub_query."""
    reformulated = ReformulatedQuery(
        type="decomposed",
        sub_queries=[
            SubQuery(query="WPS setup procedure", intent="procedure"),
            SubQuery(query="Web browser setup procedure", intent="procedure"),
        ],
        synthesis_instruction="Compare the two methods",
        language="en",
    )
    result = asyncio.run(
        hybrid_search(
            reformulated=reformulated,
            client_id=TEST_CLIENT_ID,
            copilot_id=TEST_COPILOT_ID,
            document_ids=[UUID(TEST_DOCUMENT_ID)],
        )
    )
    assert len(result) > 0
    # Every chunk should have a source_sub_query set
    for chunk in result:
        assert chunk.source_sub_query is not None
        assert chunk.source_sub_query in [
            "WPS setup procedure",
            "Web browser setup procedure",
        ]


@pytest.mark.integration
@pytest.mark.skipif(
    not _have_test_doc(),
    reason="TEST_CLIENT_ID/TEST_COPILOT_ID/TEST_DOCUMENT_ID env vars required",
)
def test_filter_isolation():
    """A query with a wrong client_id should return zero chunks."""
    reformulated = ReformulatedQuery(
        type="single",
        reformulated_query="How do I configure WPS?",
        intent="procedure",
        language="en",
    )
    result = asyncio.run(
        hybrid_search(
            reformulated=reformulated,
            client_id="bogus_client_id_does_not_exist",
            copilot_id=TEST_COPILOT_ID,
            document_ids=[UUID(TEST_DOCUMENT_ID)],
        )
    )
    assert result == [], "Wrong client_id must not leak chunks across tenants"
