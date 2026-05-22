from io import BytesIO
from urllib.parse import urlparse
from zipfile import BadZipFile, ZipFile

import magic

from models.extraction import DetectedFormat, FormatDetectionResult


DOCX_MIME_TYPES = {
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
PPTX_MIME_TYPES = {
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}
XLSX_MIME_TYPES = {
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


def format_detector(file_name: str | None, file_bytes: bytes) -> FormatDetectionResult:
    sample = file_bytes[:4096]
    mime_type = magic.from_buffer(sample, mime=True)
    description = magic.from_buffer(sample)

    detected_url = _detect_url_payload(file_bytes, mime_type)
    if detected_url:
        return FormatDetectionResult(
            detected_format=DetectedFormat.URL,
            mime_type=mime_type,
            description=description,
            detected_url=detected_url,
        )

    if mime_type == "application/pdf":
        return FormatDetectionResult(
            detected_format=DetectedFormat.PDF,
            mime_type=mime_type,
            description=description,
        )

    if mime_type in DOCX_MIME_TYPES:
        return FormatDetectionResult(
            detected_format=DetectedFormat.DOCX,
            mime_type=mime_type,
            description=description,
        )

    if mime_type in PPTX_MIME_TYPES:
        return FormatDetectionResult(
            detected_format=DetectedFormat.PPTX,
            mime_type=mime_type,
            description=description,
        )

    if mime_type in XLSX_MIME_TYPES:
        return FormatDetectionResult(
            detected_format=DetectedFormat.XLSX,
            mime_type=mime_type,
            description=description,
        )

    if mime_type.startswith("image/"):
        return FormatDetectionResult(
            detected_format=DetectedFormat.IMAGE_ONLY,
            mime_type=mime_type,
            description=description,
        )

    ooxml_format = _detect_ooxml_format(file_bytes)
    if ooxml_format is not None:
        return FormatDetectionResult(
            detected_format=ooxml_format,
            mime_type=mime_type,
            description=description,
        )

    return FormatDetectionResult(
        detected_format=DetectedFormat.UNSUPPORTED,
        mime_type=mime_type,
        description=description if file_name is None else f"{description} ({file_name})",
    )


def _detect_url_payload(file_bytes: bytes, mime_type: str) -> str | None:
    if mime_type not in {"text/plain", "text/uri-list", "application/octet-stream"}:
        return None

    text = file_bytes.decode("utf-8", errors="ignore").strip()
    if not text:
        return None

    parsed = urlparse(text)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return text
    return None


def _detect_ooxml_format(file_bytes: bytes) -> DetectedFormat | None:
    try:
        with ZipFile(BytesIO(file_bytes)) as archive:
            names = set(archive.namelist())
    except BadZipFile:
        return None

    if "word/document.xml" in names:
        return DetectedFormat.DOCX
    if "ppt/presentation.xml" in names:
        return DetectedFormat.PPTX
    if "xl/workbook.xml" in names:
        return DetectedFormat.XLSX
    return None
