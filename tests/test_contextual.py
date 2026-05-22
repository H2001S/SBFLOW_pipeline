import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from models.chunking import AssembledChunk
from services.contextual import (
    ChunkEnrichmentOutput,
    _VALID_PRIMARY_INTENTS,
    generate_contextual_prefixes,
)


def _make_chunk(index: int = 0, text: str = "Some chunk text") -> AssembledChunk:
    return AssembledChunk(
        chunk_id=f"chunk-{index:04d}",
        chunk_index=index,
        document_id="doc-001",
        semantic_unit="section",
        page_start=1,
        page_end=1,
        text=text,
        char_count=len(text),
        estimated_tokens=len(text) // 4,
        split_reason="section_boundary",
    )


class TestChunkEnrichmentOutput:
    def test_valid_primary_intents_accepted(self) -> None:
        for intent in _VALID_PRIMARY_INTENTS:
            output = ChunkEnrichmentOutput(
                contextual_prefix="A prefix.",
                has_procedure=False,
                has_warning=False,
                has_specification=False,
                primary_intent=intent,
            )
            assert output.primary_intent == intent

    def test_invalid_primary_intent_falls_back_to_other(self) -> None:
        output = ChunkEnrichmentOutput(
            contextual_prefix="A prefix.",
            has_procedure=True,
            has_warning=False,
            has_specification=False,
            primary_intent="nonsense_value",
        )
        assert output.primary_intent == "other"

    def test_primary_intent_normalized_to_lowercase(self) -> None:
        output = ChunkEnrichmentOutput(
            contextual_prefix="A prefix.",
            has_procedure=False,
            has_warning=True,
            has_specification=False,
            primary_intent="  Procedure  ",
        )
        assert output.primary_intent == "procedure"

    def test_all_booleans_can_be_true(self) -> None:
        output = ChunkEnrichmentOutput(
            contextual_prefix="prefix",
            has_procedure=True,
            has_warning=True,
            has_specification=True,
            primary_intent="procedure",
        )
        assert output.has_procedure is True
        assert output.has_warning is True
        assert output.has_specification is True


class TestFieldPropagation:
    def test_enrichment_fields_propagate_to_assembled_chunk(self) -> None:
        chunk = _make_chunk()
        assert chunk.has_procedure is False
        assert chunk.has_warning is False
        assert chunk.has_specification is False
        assert chunk.primary_intent == "other"

        updated = chunk.model_copy(
            update={
                "contextual_prefix": "This chunk covers installation steps.",
                "has_procedure": True,
                "has_warning": True,
                "has_specification": False,
                "primary_intent": "procedure",
            }
        )
        assert updated.contextual_prefix == "This chunk covers installation steps."
        assert updated.has_procedure is True
        assert updated.has_warning is True
        assert updated.has_specification is False
        assert updated.primary_intent == "procedure"
        # Original unchanged
        assert chunk.has_procedure is False

    def test_assembled_chunk_serializes_new_fields(self) -> None:
        chunk = _make_chunk()
        updated = chunk.model_copy(
            update={
                "has_procedure": True,
                "has_specification": True,
                "primary_intent": "specification",
            }
        )
        data = updated.model_dump(mode="json")
        assert data["has_procedure"] is True
        assert data["has_warning"] is False
        assert data["has_specification"] is True
        assert data["primary_intent"] == "specification"


class TestGenerateContextualPrefixes:
    def test_disabled_returns_chunks_unchanged(self) -> None:
        chunks = [_make_chunk(0), _make_chunk(1)]

        with patch("services.contextual.get_settings") as mock_settings:
            mock_settings.return_value.contextual_prefix_enabled = False
            result = asyncio.run(
                generate_contextual_prefixes(chunks=chunks, summary="A summary.")
            )

        assert result is chunks

    def test_empty_chunks_returns_empty(self) -> None:
        with patch("services.contextual.get_settings") as mock_settings:
            mock_settings.return_value.contextual_prefix_enabled = True
            result = asyncio.run(
                generate_contextual_prefixes(chunks=[], summary="A summary.")
            )

        assert result == []

    def test_llm_response_populates_all_fields(self) -> None:
        chunks = [_make_chunk(0, text="Step 1: Open the valve. Step 2: Check pressure.")]

        mock_llm_result = ChunkEnrichmentOutput(
            contextual_prefix="This section covers the valve operation procedure.",
            has_procedure=True,
            has_warning=False,
            has_specification=True,
            primary_intent="procedure",
        )

        with (
            patch("services.contextual.get_settings") as mock_settings,
            patch("services.contextual.resolve_provider_request"),
            patch(
                "services.contextual.request_structured_output",
                new_callable=AsyncMock,
                return_value=mock_llm_result,
            ),
        ):
            mock_settings.return_value.contextual_prefix_enabled = True
            mock_settings.return_value.contextual_prefix_max_concurrency = 5
            result = asyncio.run(
                generate_contextual_prefixes(chunks=chunks, summary="A test doc.")
            )

        assert len(result) == 1
        enriched = result[0]
        assert enriched.contextual_prefix == "This section covers the valve operation procedure."
        assert enriched.has_procedure is True
        assert enriched.has_warning is False
        assert enriched.has_specification is True
        assert enriched.primary_intent == "procedure"

    def test_llm_failure_leaves_defaults(self) -> None:
        chunks = [_make_chunk(0)]

        with (
            patch("services.contextual.get_settings") as mock_settings,
            patch("services.contextual.resolve_provider_request"),
            patch(
                "services.contextual.request_structured_output",
                new_callable=AsyncMock,
                side_effect=RuntimeError("API error"),
            ),
        ):
            mock_settings.return_value.contextual_prefix_enabled = True
            mock_settings.return_value.contextual_prefix_max_concurrency = 5
            result = asyncio.run(
                generate_contextual_prefixes(chunks=chunks, summary="A test doc.")
            )

        assert len(result) == 1
        assert result[0].contextual_prefix == ""
        assert result[0].has_procedure is False
        assert result[0].has_warning is False
        assert result[0].has_specification is False
        assert result[0].primary_intent == "other"
