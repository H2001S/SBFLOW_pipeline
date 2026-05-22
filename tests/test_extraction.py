import asyncio
import json
from io import BytesIO
from types import SimpleNamespace

import httpx
from docx import Document

from models.extraction import (
    DetectedFormat,
    ExtractedPage,
    ExtractionQualityMetrics,
    ExtractionQualityResult,
    ExtractionResult,
    FormatDetectionResult,
)
from services import extraction as extraction_service
from services.extraction import _extract_docx_document
from services import mineru as mineru_service
from services.quality import evaluate_extraction_quality


def test_docx_extraction_preserves_heading_paragraph_and_table_structure() -> None:
    buffer = BytesIO()
    document = Document()
    document.add_heading("Candidate Summary", level=1)
    document.add_paragraph("Python engineer with FastAPI experience.")
    table = document.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text = "Skill"
    table.rows[0].cells[1].text = "Level"
    table.rows[1].cells[0].text = "Python"
    table.rows[1].cells[1].text = "Senior"
    document.save(buffer)

    extraction = _extract_docx_document(
        file_name="candidate.docx",
        file_bytes=buffer.getvalue(),
        mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

    assert extraction.parser == "python-docx"
    assert extraction.pages[0].markdown is not None
    assert "# Candidate Summary" in extraction.pages[0].markdown
    assert "Python engineer with FastAPI experience." in extraction.pages[0].markdown
    assert "| Skill | Level |" in extraction.pages[0].markdown
    assert extraction.quality.metrics.has_tables_detected is True


def test_quality_score_is_deterministic() -> None:
    pages = [
        ExtractedPage(
            page_number=1,
            text="A clean page of extracted text." * 40,
            markdown=None,
            char_count=len("A clean page of extracted text." * 40),
            has_tables=True,
            has_images=False,
        ),
        ExtractedPage(
            page_number=2,
            text="Second clean page." * 30,
            markdown=None,
            char_count=len("Second clean page." * 30),
            has_tables=False,
            has_images=True,
        ),
    ]

    first = evaluate_extraction_quality(
        pages,
        has_tables_detected=True,
        has_images_detected=True,
    )
    second = evaluate_extraction_quality(
        pages,
        has_tables_detected=True,
        has_images_detected=True,
    )

    assert first == second


def test_quality_score_drops_for_broken_detected_table() -> None:
    well_formed = [
        ExtractedPage(
            page_number=1,
            text="Tabular summary" * 50,
            markdown="| Skill | Level |\n| --- | --- |\n| Python | Senior |",
            char_count=len("Tabular summary" * 50),
            has_tables=True,
            has_images=False,
        )
    ]
    broken = [
        ExtractedPage(
            page_number=1,
            text="Tabular summary" * 50,
            markdown="Skill | Level\nPython Senior\nGo | Mid",
            char_count=len("Tabular summary" * 50),
            has_tables=True,
            has_images=False,
        )
    ]

    good_score = evaluate_extraction_quality(
        well_formed,
        has_tables_detected=True,
        has_images_detected=False,
    )
    broken_score = evaluate_extraction_quality(
        broken,
        has_tables_detected=True,
        has_images_detected=False,
    )

    assert good_score.metrics.table_integrity_score > broken_score.metrics.table_integrity_score
    assert good_score.quality_score > broken_score.quality_score


def test_mineru_normalization_builds_expected_extraction_shape(
    tmp_path,
    monkeypatch,
) -> None:
    result_root = tmp_path / "candidate-summary" / "auto"
    images_dir = result_root / "images"
    images_dir.mkdir(parents=True)
    (images_dir / "figure.png").write_bytes(b"fake-image")
    (result_root / "candidate-summary_content_list_v2.json").write_text(
        json.dumps(
            [
                [
                    {
                        "type": "title",
                        "content": {
                            "title_content": [{"type": "text", "content": "Candidate Summary"}],
                            "level": 1,
                        },
                        "bbox": [0, 0, 100, 20],
                    },
                    {
                        "type": "paragraph",
                        "content": {
                            "paragraph_content": [
                                {"type": "text", "content": "Python engineer with FastAPI experience."}
                            ]
                        },
                        "bbox": [0, 20, 100, 40],
                    },
                    {
                        "type": "table",
                        "content": {
                            "html": (
                                "<table><tr><td>Skill</td><td>Level</td></tr>"
                                "<tr><td>Python</td><td>Senior</td></tr></table>"
                            )
                        },
                        "bbox": [0, 40, 100, 80],
                    },
                    {
                        "type": "image",
                        "content": {
                            "image_source": {"path": "images/figure.png"},
                            "image_caption": [{"type": "text", "content": "Architecture diagram"}],
                            "image_footnote": [],
                        },
                        "bbox": [10, 90, 90, 160],
                    },
                ],
                [
                    {
                        "type": "paragraph",
                        "content": {
                            "paragraph_content": [
                                {"type": "text", "content": "Second page summary."}
                            ]
                        },
                        "bbox": [0, 0, 100, 20],
                    }
                ],
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        mineru_service,
        "upload_bytes_to_supabase_storage",
        lambda **kwargs: {
            "storage_path": "extractions/images/fake.png",
            "signed_url": "https://example.com/fake.png",
            "mime_type": kwargs["content_type"],
        },
    )

    extraction = mineru_service._normalize_mineru_output(
        extract_root=tmp_path,
        mime_type="application/pdf",
        detected_format=DetectedFormat.PDF,
        parser_name="mineru:hybrid-auto-engine",
    )

    assert extraction.parser == "mineru:hybrid-auto-engine"
    assert len(extraction.pages) == 2
    assert extraction.pages[0].has_tables is True
    assert extraction.pages[0].has_images is True
    assert "# Candidate Summary" in (extraction.pages[0].markdown or "")
    assert "Python engineer with FastAPI experience." in extraction.pages[0].text
    assert "| Skill | Level |" in (extraction.pages[0].markdown or "")
    assert len(extraction.images) == 1
    assert extraction.images[0].page_number == 1
    assert extraction.quality.metrics.has_tables_detected is True
    assert extraction.quality.metrics.has_images_detected is True
    assert extraction.structure_manifest is not None
    assert extraction.structure_manifest.page_count == 2
    assert extraction.structure_manifest.total_blocks == 5
    assert extraction.structure_manifest.heading_count == 1
    assert extraction.structure_manifest.table_count == 1
    assert extraction.structure_manifest.image_count == 1
    assert extraction.structure_manifest.headings[0].title == "Candidate Summary"
    assert extraction.structure_manifest.pages[0].blocks[0].structural_role == "heading"
    assert extraction.structure_manifest.pages[0].blocks[2].structural_role == "table"
    assert extraction.structure_manifest.pages[0].blocks[3].structural_role == "image"


def test_extract_document_routes_xlsx_to_mineru_when_provider_is_mineru(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        extraction_service,
        "get_settings",
        lambda: SimpleNamespace(extraction_provider="mineru"),
    )
    monkeypatch.setattr(
        extraction_service,
        "format_detector",
        lambda file_name, file_bytes: FormatDetectionResult(
            detected_format=DetectedFormat.XLSX,
            mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            description="xlsx document",
        ),
    )

    async def fake_extract_with_mineru(**kwargs) -> ExtractionResult:
        captured.update(kwargs)
        return ExtractionResult(
            detected_format=DetectedFormat.XLSX,
            mime_type=kwargs["mime_type"],
            parser="mineru",
            pages=[
                ExtractedPage(
                    page_number=1,
                    text="Budget worksheet",
                    markdown="Budget worksheet",
                    char_count=len("Budget worksheet"),
                    has_tables=True,
                    has_images=False,
                )
            ],
            structured_text="[[PAGE 1]]\nBudget worksheet",
            images=[],
            quality=ExtractionQualityResult(
                quality_score=100,
                metrics=ExtractionQualityMetrics(
                    avg_chars_per_page=16.0,
                    garbled_char_ratio=0.0,
                    has_tables_detected=True,
                    has_images_detected=False,
                    table_integrity_score=1.0,
                ),
            ),
        )

    monkeypatch.setattr(extraction_service, "extract_with_mineru", fake_extract_with_mineru)

    detection, extraction = asyncio.run(
        extraction_service.extract_document(
            file_name="budget.xlsx",
            file_bytes=b"fake-sheet",
        )
    )

    assert detection.detected_format == DetectedFormat.XLSX
    assert extraction.parser == "mineru"
    assert captured["detected_format"] == DetectedFormat.XLSX


def test_mineru_form_data_builds_valid_multipart_request() -> None:
    settings = SimpleNamespace(
        mineru_langs="en,fr",
        mineru_backend="hybrid-auto-engine",
        mineru_parse_method="auto",
        mineru_formula_enable=True,
        mineru_table_enable=True,
    )

    form_data = mineru_service._build_form_data(settings)

    with httpx.Client() as client:
        request = client.build_request(
            "POST",
            "http://127.0.0.1:8001/tasks",
            data=form_data,
            files={"files": ("sample.pdf", b"pdf-bytes", "application/pdf")},
        )
        body = b"".join(request.stream)

    assert b'name="lang_list"' in body
    assert b"\r\nen\r\n" in body
    assert b"\r\nfr\r\n" in body
    assert b'name="files"; filename="sample.pdf"' in body
