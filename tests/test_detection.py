from io import BytesIO
from zipfile import ZipFile

from docx import Document
from PIL import Image

from models.extraction import DetectedFormat
from services.detection import format_detector


def test_format_detector_identifies_pdf() -> None:
    result = format_detector("sample.pdf", b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n")
    assert result.detected_format == DetectedFormat.PDF


def test_format_detector_identifies_url_payload() -> None:
    result = format_detector("link.txt", b"https://example.com/jobs/42\n")
    assert result.detected_format == DetectedFormat.URL
    assert result.detected_url == "https://example.com/jobs/42"


def test_format_detector_identifies_docx_from_zip_structure() -> None:
    buffer = BytesIO()
    document = Document()
    document.add_heading("Hiring Plan", level=1)
    document.save(buffer)

    result = format_detector("sample.docx", buffer.getvalue())
    assert result.detected_format == DetectedFormat.DOCX


def test_format_detector_identifies_pptx_from_zip_structure() -> None:
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types />")
        archive.writestr("ppt/presentation.xml", "<presentation />")

    result = format_detector("slides.pptx", buffer.getvalue())
    assert result.detected_format == DetectedFormat.PPTX


def test_format_detector_identifies_xlsx_from_zip_structure() -> None:
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types />")
        archive.writestr("xl/workbook.xml", "<workbook />")

    result = format_detector("sheet.xlsx", buffer.getvalue())
    assert result.detected_format == DetectedFormat.XLSX


def test_format_detector_identifies_image_only() -> None:
    buffer = BytesIO()
    Image.new("RGB", (10, 10), color="white").save(buffer, format="PNG")

    result = format_detector("image.png", buffer.getvalue())
    assert result.detected_format == DetectedFormat.IMAGE_ONLY
