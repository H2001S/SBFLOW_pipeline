"""Tests for document routing."""

from __future__ import annotations

import asyncio

import pytest
from uuid import uuid4

from models.retrieval import (
    NoDocumentsError,
    ReformulatedQuery,
    RoutingDecision,
    SubQuery,
)
from services.retriever.routing import (
    _derive_document_name,
    route_documents,
)
from utils.supabase import get_supabase_client


# ============================================================
# Unit tests (no external dependencies)
# ============================================================


def test_derive_document_name_basic():
    assert _derive_document_name("manual.pdf") == "manual"


def test_derive_document_name_with_underscores():
    assert (
        _derive_document_name("uploads/abc/TP-Link_RE335_User_Guide.pdf")
        == "TP Link RE335 User Guide"
    )


def test_derive_document_name_with_hyphens():
    assert _derive_document_name("safety-manual.pdf") == "safety manual"


def test_derive_document_name_empty():
    assert _derive_document_name("") == ""


# ============================================================
# Integration tests — hit Supabase + real API
# ============================================================


@pytest.fixture
def supabase():
    return get_supabase_client()


@pytest.fixture
def empty_copilot(supabase):
    """A copilot with no documents."""
    return {
        "client_id": "test_client_routing_empty",
        "copilot_id": "test_copilot_routing_empty",
    }


@pytest.fixture
def single_doc_copilot(supabase):
    """A copilot with exactly one document. Cleans up after."""
    client_id = "test_client_routing_single"
    copilot_id = "test_copilot_routing_single"

    # Create a fake job first since documents.job_id is required
    job_result = supabase.table("jobs").insert({
        "job_id": str(uuid4()),
        "client_id": client_id,
        "copilot_id": copilot_id,
        "status": "completed",
        "file_path": "uploads/test/Single_Document_Manual.pdf",
    }).execute()
    job_id = job_result.data[0]["job_id"]

    doc_result = supabase.table("documents").insert({
        "job_id": job_id,
        "client_id": client_id,
        "copilot_id": copilot_id,
        "file_path": "uploads/test/Single_Document_Manual.pdf",
        "short_description": "Test manual for the single-document routing test.",
    }).execute()
    doc_id = doc_result.data[0]["document_id"]

    yield {
        "client_id": client_id,
        "copilot_id": copilot_id,
        "document_id": doc_id,
        "job_id": job_id,
    }

    # Cleanup (cascade deletes the document)
    supabase.table("jobs").delete().eq("job_id", job_id).execute()


@pytest.fixture
def multi_doc_copilot(supabase):
    """A copilot with multiple distinct documents. Cleans up after."""
    client_id = "test_client_routing_multi"
    copilot_id = "test_copilot_routing_multi"

    job_ids = []
    docs_data = [
        {
            "file_path": "uploads/test/TP-Link_RE335_Setup_Guide.pdf",
            "short_description": "Setup and configuration manual for the TP-Link RE335 Wi-Fi range extender for home users.",
        },
        {
            "file_path": "uploads/test/Niko_Home_Control_II_Installation.pdf",
            "short_description": "Electrical installation manual for Niko Home Control II smart home systems for licensed installers.",
        },
    ]

    created_doc_ids = []

    for doc_data in docs_data:
        job_result = supabase.table("jobs").insert({
            "job_id": str(uuid4()),
            "client_id": client_id,
            "copilot_id": copilot_id,
            "status": "completed",
            "file_path": doc_data["file_path"],
        }).execute()
        job_id = job_result.data[0]["job_id"]
        job_ids.append(job_id)

        doc_result = supabase.table("documents").insert({
            "job_id": job_id,
            "client_id": client_id,
            "copilot_id": copilot_id,
            "file_path": doc_data["file_path"],
            "short_description": doc_data["short_description"],
        }).execute()
        created_doc_ids.append(doc_result.data[0]["document_id"])

    yield {
        "client_id": client_id,
        "copilot_id": copilot_id,
        "document_ids": created_doc_ids,
    }

    # Cleanup
    for job_id in job_ids:
        supabase.table("jobs").delete().eq("job_id", job_id).execute()


def _make_reformulated_single(query: str) -> ReformulatedQuery:
    return ReformulatedQuery(
        type="single",
        reformulated_query=query,
        intent="procedure",
        language="en",
    )


def _make_reformulated_decomposed(
    original_subqueries: list[str],
    synthesis: str = "Compare the items",
) -> ReformulatedQuery:
    return ReformulatedQuery(
        type="decomposed",
        sub_queries=[
            SubQuery(query=q, intent="procedure") for q in original_subqueries
        ],
        synthesis_instruction=synthesis,
        language="en",
    )


@pytest.mark.integration
def test_no_documents_raises(empty_copilot):
    with pytest.raises(NoDocumentsError):
        asyncio.run(route_documents(
            reformulated=_make_reformulated_single("how do I install"),
            client_id=empty_copilot["client_id"],
            copilot_id=empty_copilot["copilot_id"],
            original_query="how do I install",
        ))


@pytest.mark.integration
def test_single_document_copilot_skips_llm(single_doc_copilot):
    """When the copilot has only one document, no LLM call should be made."""
    result = asyncio.run(route_documents(
        reformulated=_make_reformulated_single("how do I install"),
        client_id=single_doc_copilot["client_id"],
        copilot_id=single_doc_copilot["copilot_id"],
        original_query="how do I install",
    ))

    assert isinstance(result, RoutingDecision)
    assert result.action == "route"
    assert len(result.document_ids) == 1
    assert str(result.document_ids[0]) == single_doc_copilot["document_id"]


@pytest.mark.integration
def test_clear_match_routes_to_one_document(multi_doc_copilot):
    """A query mentioning a specific product should route to the matching document."""
    result = asyncio.run(route_documents(
        reformulated=_make_reformulated_single("How do I configure the TP-Link RE335 via WPS?"),
        client_id=multi_doc_copilot["client_id"],
        copilot_id=multi_doc_copilot["copilot_id"],
        original_query="How do I configure the TP-Link RE335 via WPS?",
    ))

    assert result.action == "route"
    assert len(result.document_ids) >= 1
    # The TP-Link doc should be in the result
    doc_id_strs = [str(d) for d in result.document_ids]
    tp_link_id = multi_doc_copilot["document_ids"][0]
    assert tp_link_id in doc_id_strs


@pytest.mark.integration
def test_decomposed_query_routes_once(multi_doc_copilot):
    """A decomposed query should still route based on the original full query."""
    result = asyncio.run(route_documents(
        reformulated=_make_reformulated_decomposed(
            ["TP-Link RE335 WPS setup", "TP-Link RE335 web setup"],
            synthesis="Compare the two methods",
        ),
        client_id=multi_doc_copilot["client_id"],
        copilot_id=multi_doc_copilot["copilot_id"],
        original_query="Compare WPS setup with web setup for the TP-Link RE335",
    ))

    assert result.action == "route"
    # Should route to the TP-Link doc, not the Niko doc
    doc_id_strs = [str(d) for d in result.document_ids]
    tp_link_id = multi_doc_copilot["document_ids"][0]
    assert tp_link_id in doc_id_strs
