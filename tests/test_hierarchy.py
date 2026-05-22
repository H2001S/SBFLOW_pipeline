"""Tests for heading hierarchy reclassification."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

from models.document import (
    DocumentStructureBlock,
    DocumentStructureHeading,
    DocumentStructureManifest,
    DocumentStructurePage,
)
from services.hierarchy import reclassify_heading_levels


def _make_heading_block(
    block_id: str,
    page_number: int,
    block_index: int,
    title: str,
    level: int = 2,
) -> DocumentStructureBlock:
    return DocumentStructureBlock(
        block_id=block_id,
        page_number=page_number,
        block_index=block_index,
        block_type="heading",
        structural_role="heading",
        heading_level=level,
        text_preview=title,
        text=title,
        char_count=len(title),
    )


def _make_content_block(
    block_id: str,
    page_number: int,
    block_index: int,
    text: str = "Some content here.",
) -> DocumentStructureBlock:
    return DocumentStructureBlock(
        block_id=block_id,
        page_number=page_number,
        block_index=block_index,
        block_type="text",
        structural_role="body",
        text_preview=text[:50],
        text=text,
        char_count=len(text),
    )


def _build_abb_manifest() -> DocumentStructureManifest:
    """Simulate ABB Page 38 pattern: all headings at level 2."""
    blocks = [
        _make_heading_block("b1", 38, 0, "Parameter settings Sensor/switch actuator, 1/1gang"),
        _make_content_block("b2", 38, 1, "This section describes parameters."),
        _make_heading_block("b3", 38, 2, "Actuator settings"),
        _make_content_block("b4", 38, 3, "Configure actuator output."),
        _make_heading_block("b5", 38, 4, "Sensor settings"),
        _make_content_block("b6", 38, 5, "Configure sensor input."),
        _make_heading_block("b7", 38, 6, "Rocker settings"),
        _make_content_block("b8", 38, 7, "Configure rocker buttons."),
    ]
    page = DocumentStructurePage(
        page_number=38,
        block_count=len(blocks),
        char_count=sum(b.char_count for b in blocks),
        has_tables=False,
        has_images=False,
        headings=["Parameter settings Sensor/switch actuator, 1/1gang",
                  "Actuator settings", "Sensor settings", "Rocker settings"],
        blocks=blocks,
    )
    headings = [
        DocumentStructureHeading(block_id="b1", page_number=38, level=2,
                                 title="Parameter settings Sensor/switch actuator, 1/1gang"),
        DocumentStructureHeading(block_id="b3", page_number=38, level=2,
                                 title="Actuator settings"),
        DocumentStructureHeading(block_id="b5", page_number=38, level=2,
                                 title="Sensor settings"),
        DocumentStructureHeading(block_id="b7", page_number=38, level=2,
                                 title="Rocker settings"),
    ]
    return DocumentStructureManifest(
        parser="mineru",
        detected_format="pdf",
        page_count=1,
        total_blocks=len(blocks),
        total_chars=sum(b.char_count for b in blocks),
        heading_count=4,
        table_count=0,
        image_count=0,
        block_type_counts={"heading": 4, "text": 4},
        headings=headings,
        pages=[page],
    )


def test_reclassify_heading_levels_abb_pattern():
    """Verify that child headings get correct parent in heading_path."""
    manifest = _build_abb_manifest()

    # Mock reclassify_headings to return correct levels:
    # b1 = level 1 (parent), b3/b5/b7 = level 2 (children)
    mock_result = [
        {"block_id": "b1", "level": 1},
        {"block_id": "b3", "level": 2},
        {"block_id": "b5", "level": 2},
        {"block_id": "b7", "level": 2},
    ]

    with patch("services.claude.reclassify_headings", new_callable=AsyncMock) as mock_fn:
        mock_fn.return_value = mock_result
        result = asyncio.run(reclassify_heading_levels(manifest=manifest))

    # Check levels were updated
    page = result.pages[0]
    assert page.blocks[0].heading_level == 1  # b1 = parent
    assert page.blocks[2].heading_level == 2  # b3 = child
    assert page.blocks[4].heading_level == 2  # b5 = child
    assert page.blocks[6].heading_level == 2  # b7 = child

    # Check heading_path: children should have parent in path
    assert page.blocks[2].heading_path == [
        "Parameter settings Sensor/switch actuator, 1/1gang",
        "Actuator settings",
    ]
    assert page.blocks[4].heading_path == [
        "Parameter settings Sensor/switch actuator, 1/1gang",
        "Sensor settings",
    ]
    assert page.blocks[6].heading_path == [
        "Parameter settings Sensor/switch actuator, 1/1gang",
        "Rocker settings",
    ]

    # Content blocks should inherit parent's heading_path
    assert page.blocks[3].heading_path == [
        "Parameter settings Sensor/switch actuator, 1/1gang",
        "Actuator settings",
    ]

    # Manifest headings list should be rebuilt
    assert len(result.headings) == 4
    assert result.headings[0].level == 1
    assert result.headings[1].level == 2


def test_reclassify_skips_few_headings():
    """Documents with fewer than 3 headings should be returned unchanged."""
    blocks = [
        _make_heading_block("b1", 1, 0, "Title", level=2),
        _make_heading_block("b2", 1, 1, "Subtitle", level=2),
    ]
    page = DocumentStructurePage(
        page_number=1,
        block_count=2,
        char_count=sum(b.char_count for b in blocks),
        has_tables=False,
        has_images=False,
        headings=["Title", "Subtitle"],
        blocks=blocks,
    )
    manifest = DocumentStructureManifest(
        parser="mineru",
        detected_format="pdf",
        page_count=1,
        total_blocks=2,
        total_chars=sum(b.char_count for b in blocks),
        heading_count=2,
        table_count=0,
        image_count=0,
        block_type_counts={"heading": 2},
        headings=[
            DocumentStructureHeading(block_id="b1", page_number=1, level=2, title="Title"),
            DocumentStructureHeading(block_id="b2", page_number=1, level=2, title="Subtitle"),
        ],
        pages=[page],
    )

    result = asyncio.run(reclassify_heading_levels(manifest=manifest))
    # Should be unchanged — levels stay at 2
    assert result.pages[0].blocks[0].heading_level == 2
    assert result.pages[0].blocks[1].heading_level == 2


def test_reclassify_handles_exception_gracefully():
    """On LLM failure, original manifest is returned unchanged."""
    manifest = _build_abb_manifest()

    with patch("services.claude.reclassify_headings", new_callable=AsyncMock) as mock_fn:
        mock_fn.side_effect = RuntimeError("API timeout")
        result = asyncio.run(reclassify_heading_levels(manifest=manifest))

    # All levels should remain at 2 (original)
    page = result.pages[0]
    assert page.blocks[0].heading_level == 2
    assert page.blocks[2].heading_level == 2
