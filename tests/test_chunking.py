from models.document import DocumentStrategy, DocumentStructureManifest
from models.extraction import (
    DetectedFormat,
    ExtractedPage,
    ExtractionQualityMetrics,
    ExtractionQualityResult,
    ExtractionResult,
)
from services.chunking import build_chunk_plan


def test_build_chunk_plan_keeps_section_boundaries_and_merges_soft_units() -> None:
    manifest = DocumentStructureManifest.model_validate(
        {
            "parser": "mineru:pipeline",
            "detected_format": "pdf",
            "page_count": 1,
            "total_blocks": 6,
            "total_chars": 1162,
            "heading_count": 2,
            "table_count": 1,
            "image_count": 1,
            "block_type_counts": {"title": 2, "paragraph": 2, "table": 1, "image": 1},
            "headings": [
                {"block_id": "p1-b0", "page_number": 1, "level": 1, "title": "Overview"},
                {"block_id": "p1-b4", "page_number": 1, "level": 1, "title": "Implementation"},
            ],
            "pages": [
                {
                    "page_number": 1,
                    "block_count": 6,
                    "char_count": 1162,
                    "has_tables": True,
                    "has_images": True,
                    "headings": ["Overview", "Implementation"],
                    "blocks": [
                        {
                            "block_id": "p1-b0",
                            "page_number": 1,
                            "block_index": 0,
                            "block_type": "title",
                            "structural_role": "heading",
                            "heading_level": 1,
                            "heading_path": ["Overview"],
                            "text_preview": "Overview",
                            "char_count": 22,
                            "has_table": False,
                            "has_image": False,
                            "bbox": None,
                            "image_relative_path": None,
                        },
                        {
                            "block_id": "p1-b1",
                            "page_number": 1,
                            "block_index": 1,
                            "block_type": "paragraph",
                            "structural_role": "paragraph",
                            "heading_level": None,
                            "heading_path": ["Overview"],
                            "text_preview": "Overview text",
                            "char_count": 520,
                            "has_table": False,
                            "has_image": False,
                            "bbox": None,
                            "image_relative_path": None,
                        },
                        {
                            "block_id": "p1-b2",
                            "page_number": 1,
                            "block_index": 2,
                            "block_type": "table",
                            "structural_role": "table",
                            "heading_level": None,
                            "heading_path": ["Overview"],
                            "text_preview": "| A | B |",
                            "char_count": 120,
                            "has_table": True,
                            "has_image": False,
                            "bbox": None,
                            "image_relative_path": None,
                        },
                        {
                            "block_id": "p1-b3",
                            "page_number": 1,
                            "block_index": 3,
                            "block_type": "image",
                            "structural_role": "image",
                            "heading_level": None,
                            "heading_path": ["Overview"],
                            "text_preview": "System diagram",
                            "char_count": 40,
                            "has_table": False,
                            "has_image": True,
                            "bbox": None,
                            "image_relative_path": "figures/system.png",
                        },
                        {
                            "block_id": "p1-b4",
                            "page_number": 1,
                            "block_index": 4,
                            "block_type": "title",
                            "structural_role": "heading",
                            "heading_level": 1,
                            "heading_path": ["Implementation"],
                            "text_preview": "Implementation",
                            "char_count": 28,
                            "has_table": False,
                            "has_image": False,
                            "bbox": None,
                            "image_relative_path": None,
                        },
                        {
                            "block_id": "p1-b5",
                            "page_number": 1,
                            "block_index": 5,
                            "block_type": "paragraph",
                            "structural_role": "paragraph",
                            "heading_level": None,
                            "heading_path": ["Implementation"],
                            "text_preview": "Implementation text",
                            "char_count": 432,
                            "has_table": False,
                            "has_image": False,
                            "bbox": None,
                            "image_relative_path": None,
                        },
                    ],
                }
            ],
        }
    )
    extraction = _extraction_with_manifest(manifest)
    strategy = _strategy(
        chunk_boundaries=["heading", "page_break"],
        never_split=["table"],
        semantic_unit="section",
        target_chunk_tokens=220,
        max_chunk_tokens=300,
        overlap_strategy="carry the final sentence into the next chunk",
    )

    plan = build_chunk_plan(
        detected_format=DetectedFormat.PDF,
        extraction=extraction,
        strategy=strategy,
    )

    assert plan.total_chunks == 2
    assert plan.chunks[0].block_ids == ["p1-b0", "p1-b1", "p1-b2", "p1-b3"]
    assert plan.chunks[0].has_tables is True
    assert plan.chunks[0].has_images is True
    assert plan.chunks[1].block_ids == ["p1-b4", "p1-b5"]
    assert plan.chunks[1].overlap_from_previous_block_ids == ["p1-b1"]
    assert plan.chunks[1].heading_path == ["Implementation"]


def test_build_chunk_plan_splits_large_section_at_token_ceiling() -> None:
    manifest = DocumentStructureManifest.model_validate(
        {
            "parser": "mineru:pipeline",
            "detected_format": "pdf",
            "page_count": 1,
            "total_blocks": 6,
            "total_chars": 3020,
            "heading_count": 1,
            "table_count": 0,
            "image_count": 0,
            "block_type_counts": {"title": 1, "paragraph": 5},
            "headings": [{"block_id": "p1-b0", "page_number": 1, "level": 1, "title": "Operations manual"}],
            "pages": [
                {
                    "page_number": 1,
                    "block_count": 6,
                    "char_count": 3020,
                    "has_tables": False,
                    "has_images": False,
                    "headings": ["Operations manual"],
                    "blocks": [
                        {
                            "block_id": "p1-b0",
                            "page_number": 1,
                            "block_index": 0,
                            "block_type": "title",
                            "structural_role": "heading",
                            "heading_level": 1,
                            "heading_path": ["Operations manual"],
                            "text_preview": "Operations manual",
                            "char_count": 20,
                            "has_table": False,
                            "has_image": False,
                            "bbox": None,
                            "image_relative_path": None,
                        },
                        *[
                            {
                                "block_id": f"p1-b{index}",
                                "page_number": 1,
                                "block_index": index,
                                "block_type": "paragraph",
                                "structural_role": "paragraph",
                                "heading_level": None,
                                "heading_path": ["Operations manual"],
                                "text_preview": f"Paragraph {index}",
                                "char_count": 600,
                                "has_table": False,
                                "has_image": False,
                                "bbox": None,
                                "image_relative_path": None,
                            }
                            for index in range(1, 6)
                        ],
                    ],
                }
            ],
        }
    )
    extraction = _extraction_with_manifest(manifest)
    strategy = _strategy(
        chunk_boundaries=["heading"],
        never_split=[],
        semantic_unit="section",
        target_chunk_tokens=250,
        max_chunk_tokens=320,
        overlap_strategy="carry the final sentence into the next chunk",
    )

    plan = build_chunk_plan(
        detected_format=DetectedFormat.PDF,
        extraction=extraction,
        strategy=strategy,
    )

    assert plan.total_chunks == 3
    assert plan.chunks[0].block_ids == ["p1-b0", "p1-b1", "p1-b2"]
    assert plan.chunks[1].block_ids == ["p1-b3", "p1-b4"]
    assert plan.chunks[2].block_ids == ["p1-b5"]
    assert all(chunk.estimated_tokens <= 320 for chunk in plan.chunks)
    assert plan.chunks[1].overlap_from_previous_block_ids == ["p1-b2"]


def test_build_chunk_plan_falls_back_to_page_level_manifest() -> None:
    extraction = ExtractionResult(
        detected_format=DetectedFormat.PDF,
        mime_type="application/pdf",
        parser="mineru:pipeline",
        pages=[
            ExtractedPage(
                page_number=1,
                text="First page text with enough content to exceed the tiny chunk threshold so it stays as a standalone chunk in the plan",
                markdown="# First page\n\nFirst page text with enough content to exceed the tiny chunk threshold so it stays as a standalone chunk in the plan. Additional filler text here.",
                char_count=200,
                has_tables=False,
                has_images=False,
            ),
            ExtractedPage(
                page_number=2,
                text="Second page text with enough content to exceed the tiny chunk threshold so it stays as a standalone chunk in the plan",
                markdown="# Second page\n\nSecond page text with enough content to exceed the tiny chunk threshold so it stays as a standalone chunk in the plan. Additional filler text here.",
                char_count=200,
                has_tables=False,
                has_images=False,
            ),
        ],
        structured_text="[[PAGE 1]]\n# First page\n\nFirst page text content.\n\n[[PAGE 2]]\n# Second page\n\nSecond page text content.",
        images=[],
        quality=ExtractionQualityResult(
            quality_score=100,
            metrics=ExtractionQualityMetrics(
                avg_chars_per_page=82.0,
                garbled_char_ratio=0.0,
                has_tables_detected=False,
                has_images_detected=False,
                table_integrity_score=1.0,
            ),
        ),
    )
    strategy = _strategy(
        chunk_boundaries=["page_break"],
        never_split=[],
        semantic_unit="page",
        target_chunk_tokens=150,
        max_chunk_tokens=220,
        overlap_strategy="no overlap",
    )

    plan = build_chunk_plan(
        detected_format=DetectedFormat.PDF,
        extraction=extraction,
        strategy=strategy,
    )

    assert plan.total_chunks == 2
    assert plan.chunks[0].block_ids == ["p1-b0"]
    assert plan.chunks[1].block_ids == ["p2-b0"]
    assert plan.estimated_overlap_tokens == 0


def test_build_chunk_plan_uses_procedure_secondary_driver_inside_sections() -> None:
    manifest = DocumentStructureManifest.model_validate(
        {
            "parser": "mineru:pipeline",
            "detected_format": "pdf",
            "page_count": 1,
            "total_blocks": 7,
            "total_chars": 2130,
            "heading_count": 1,
            "table_count": 0,
            "image_count": 0,
            "block_type_counts": {"title": 3, "paragraph": 4},
            "headings": [{"block_id": "p1-b0", "page_number": 1, "level": 1, "title": "Setup"}],
            "pages": [
                {
                    "page_number": 1,
                    "block_count": 7,
                    "char_count": 2130,
                    "has_tables": False,
                    "has_images": False,
                    "headings": ["Setup"],
                    "blocks": [
                        {
                            "block_id": "p1-b0",
                            "page_number": 1,
                            "block_index": 0,
                            "block_type": "title",
                            "structural_role": "heading",
                            "semantic_role": "heading",
                            "heading_level": 1,
                            "heading_path": ["Setup"],
                            "text_preview": "Setup",
                            "char_count": 10,
                            "has_table": False,
                            "has_image": False,
                            "bbox": None,
                            "image_relative_path": None,
                        },
                        {
                            "block_id": "p1-b1",
                            "page_number": 1,
                            "block_index": 1,
                            "block_type": "paragraph",
                            "structural_role": "paragraph",
                            "semantic_role": "paragraph",
                            "heading_level": None,
                            "heading_path": ["Setup"],
                            "text_preview": "Intro context",
                            "char_count": 220,
                            "has_table": False,
                            "has_image": False,
                            "bbox": None,
                            "image_relative_path": None,
                        },
                        {
                            "block_id": "p1-b2",
                            "page_number": 1,
                            "block_index": 2,
                            "block_type": "title",
                            "structural_role": "heading",
                            "semantic_role": "step_heading",
                            "heading_level": 2,
                            "heading_path": ["Setup"],
                            "text_preview": "1 Connect power",
                            "char_count": 18,
                            "has_table": False,
                            "has_image": False,
                            "bbox": None,
                            "image_relative_path": None,
                        },
                        {
                            "block_id": "p1-b3",
                            "page_number": 1,
                            "block_index": 3,
                            "block_type": "paragraph",
                            "structural_role": "paragraph",
                            "semantic_role": "paragraph",
                            "heading_level": None,
                            "heading_path": ["Setup"],
                            "text_preview": "Detailed instructions 1",
                            "char_count": 640,
                            "has_table": False,
                            "has_image": False,
                            "bbox": None,
                            "image_relative_path": None,
                        },
                        {
                            "block_id": "p1-b4",
                            "page_number": 1,
                            "block_index": 4,
                            "block_type": "title",
                            "structural_role": "heading",
                            "semantic_role": "step_heading",
                            "heading_level": 2,
                            "heading_path": ["Setup"],
                            "text_preview": "2 Configure app",
                            "char_count": 17,
                            "has_table": False,
                            "has_image": False,
                            "bbox": None,
                            "image_relative_path": None,
                        },
                        {
                            "block_id": "p1-b5",
                            "page_number": 1,
                            "block_index": 5,
                            "block_type": "paragraph",
                            "structural_role": "paragraph",
                            "semantic_role": "paragraph",
                            "heading_level": None,
                            "heading_path": ["Setup"],
                            "text_preview": "Detailed instructions 2",
                            "char_count": 640,
                            "has_table": False,
                            "has_image": False,
                            "bbox": None,
                            "image_relative_path": None,
                        },
                        {
                            "block_id": "p1-b6",
                            "page_number": 1,
                            "block_index": 6,
                            "block_type": "paragraph",
                            "structural_role": "paragraph",
                            "semantic_role": "note",
                            "heading_level": None,
                            "heading_path": ["Setup"],
                            "text_preview": "Important safety note",
                            "char_count": 585,
                            "has_table": False,
                            "has_image": False,
                            "bbox": None,
                            "image_relative_path": None,
                        },
                    ],
                }
            ],
        }
    )
    extraction = _extraction_with_manifest(manifest)
    strategy = DocumentStrategy(
        chunk_boundaries=["heading", "procedure_group"],
        never_split=["procedure_group"],
        semantic_unit="section",
        document_family="technical_manual",
        secondary_driver="procedure_group",
        attach_rules=["step_heading_with_body", "note_with_anchor"],
        observed_traits=["step_sequences"],
        target_chunk_tokens=220,
        max_chunk_tokens=320,
        overlap_strategy="carry the final sentence into the next chunk",
        has_images=False,
        has_tables=False,
        language="en",
        relevance_score=94,
        relevance_reason="This manual is structured around procedures and is suitable for retrieval.",
    )

    plan = build_chunk_plan(
        detected_format=DetectedFormat.PDF,
        extraction=extraction,
        strategy=strategy,
    )

    assert plan.primary_driver == "section"
    assert plan.secondary_driver == "procedure_group"
    assert plan.total_chunks == 3
    assert plan.chunks[0].block_ids == ["p1-b0", "p1-b1"]
    assert plan.chunks[1].block_ids == ["p1-b2", "p1-b3"]
    assert plan.chunks[2].block_ids == ["p1-b4", "p1-b5", "p1-b6"]


def test_build_chunk_plan_drops_empty_heading_artifacts() -> None:
    manifest = DocumentStructureManifest.model_validate(
        {
            "parser": "mineru:pipeline",
            "detected_format": "pdf",
            "page_count": 1,
            "total_blocks": 3,
            "total_chars": 420,
            "heading_count": 1,
            "table_count": 0,
            "image_count": 0,
            "block_type_counts": {"title": 2, "paragraph": 1},
            "headings": [
                {"block_id": "p1-b1", "page_number": 1, "level": 1, "title": "Real section"},
            ],
            "pages": [
                {
                    "page_number": 1,
                    "block_count": 3,
                    "char_count": 420,
                    "has_tables": False,
                    "has_images": False,
                    "headings": ["Real section"],
                    "blocks": [
                        {
                            "block_id": "p1-b0",
                            "page_number": 1,
                            "block_index": 0,
                            "block_type": "title",
                            "structural_role": "heading",
                            "semantic_role": "heading",
                            "heading_level": 1,
                            "heading_path": [],
                            "text_preview": "",
                            "char_count": 0,
                            "has_table": False,
                            "has_image": False,
                            "bbox": None,
                            "image_relative_path": None,
                        },
                        {
                            "block_id": "p1-b1",
                            "page_number": 1,
                            "block_index": 1,
                            "block_type": "title",
                            "structural_role": "heading",
                            "semantic_role": "heading",
                            "heading_level": 1,
                            "heading_path": ["Real section"],
                            "text_preview": "Real section",
                            "char_count": 12,
                            "has_table": False,
                            "has_image": False,
                            "bbox": None,
                            "image_relative_path": None,
                        },
                        {
                            "block_id": "p1-b2",
                            "page_number": 1,
                            "block_index": 2,
                            "block_type": "paragraph",
                            "structural_role": "paragraph",
                            "semantic_role": "paragraph",
                            "heading_level": None,
                            "heading_path": ["Real section"],
                            "text_preview": "Real content",
                            "char_count": 408,
                            "has_table": False,
                            "has_image": False,
                            "bbox": None,
                            "image_relative_path": None,
                        },
                    ],
                }
            ],
        }
    )
    extraction = _extraction_with_manifest(manifest)
    strategy = _strategy(
        chunk_boundaries=["heading"],
        never_split=[],
        semantic_unit="section",
        target_chunk_tokens=180,
        max_chunk_tokens=260,
        overlap_strategy="carry the final sentence into the next chunk",
    )

    plan = build_chunk_plan(
        detected_format=DetectedFormat.PDF,
        extraction=extraction,
        strategy=strategy,
    )

    assert plan.total_chunks == 1
    assert plan.chunks[0].block_ids == ["p1-b1", "p1-b2"]
    assert any(action.startswith("dropped_noise_block:p1-b0") for action in plan.repair_actions)


def _strategy(
    *,
    chunk_boundaries: list[str],
    never_split: list[str],
    semantic_unit: str,
    target_chunk_tokens: int,
    max_chunk_tokens: int,
    overlap_strategy: str,
) -> DocumentStrategy:
    return DocumentStrategy(
        chunk_boundaries=chunk_boundaries,
        never_split=never_split,
        semantic_unit=semantic_unit,
        target_chunk_tokens=target_chunk_tokens,
        max_chunk_tokens=max_chunk_tokens,
        overlap_strategy=overlap_strategy,
        has_images=True,
        has_tables=True,
        language="en",
        relevance_score=90,
        relevance_reason="The document is well structured for retrieval.",
    )


def _extraction_with_manifest(manifest: DocumentStructureManifest) -> ExtractionResult:
    return ExtractionResult(
        detected_format=DetectedFormat.PDF,
        mime_type="application/pdf",
        parser=manifest.parser,
        pages=[],
        structured_text="",
        images=[],
        quality=ExtractionQualityResult(
            quality_score=100,
            metrics=ExtractionQualityMetrics(
                avg_chars_per_page=1.0,
                garbled_char_ratio=0.0,
                has_tables_detected=manifest.table_count > 0,
                has_images_detected=manifest.image_count > 0,
                table_integrity_score=1.0,
            ),
        ),
        structure_manifest=manifest,
    )
