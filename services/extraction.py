import asyncio
import hashlib
import mimetypes
from io import BytesIO
from pathlib import Path
from typing import Awaitable, Callable

import httpx
import pymupdf
from docx import Document as DocxDocument
from docx.document import Document as DocxDocumentType
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from llama_parse import LlamaParse
from PIL import Image

from models.extraction import (
    BoundingBox,
    DetectedFormat,
    ExtractedImage,
    ExtractedPage,
    ExtractionResult,
    FormatDetectionResult,
)
from services.detection import format_detector
from services.mineru import extract_with_mineru, mineru_supports_format
from services.quality import evaluate_extraction_quality
from services.storage import upload_bytes_to_supabase_storage
from utils.config import get_settings


ProgressCallback = Callable[[int], Awaitable[None]]
WarningCallback = Callable[[str], Awaitable[None]]


async def extract_document(
    *,
    file_name: str,
    file_bytes: bytes,
    on_progress: ProgressCallback | None = None,
    on_warning: WarningCallback | None = None,
) -> tuple[FormatDetectionResult, ExtractionResult]:
    detection = format_detector(file_name, file_bytes)
    await _notify_progress(on_progress, 20)

    if detection.detected_format == DetectedFormat.UNSUPPORTED:
        raise ValueError(f"Unsupported file format: {detection.mime_type}")

    if detection.detected_format == DetectedFormat.URL:
        extraction = _extract_url_reference(detection)
        await _notify_progress(on_progress, 90)
        return detection, extraction

    if _use_mineru_provider() and mineru_supports_format(detection.detected_format):
        extraction = await extract_with_mineru(
            file_name=file_name,
            file_bytes=file_bytes,
            mime_type=detection.mime_type,
            detected_format=detection.detected_format,
            on_progress=on_progress,
        )
        return detection, extraction

    if detection.detected_format == DetectedFormat.XLSX:
        raise RuntimeError(
            "XLSX extraction requires MinerU. Set EXTRACTION_PROVIDER=mineru and MINERU_API_URL."
        )

    if detection.detected_format == DetectedFormat.PDF:
        await _notify_progress(on_progress, 35)
        extraction = await _extract_pdf_with_llamaparse(
            file_name=file_name,
            file_bytes=file_bytes,
            mime_type=detection.mime_type,
        )
        if extraction.quality.quality_score < 60:
            warning = (
                f"Extraction quality dropped below threshold at {extraction.quality.quality_score}. "
                "Falling back to PyMuPDF."
            )
            extraction.warnings.append(warning)
            await _notify_warning(on_warning, warning)
            await _notify_progress(on_progress, 75)
            fallback = await asyncio.to_thread(
                _extract_pdf_with_pymupdf,
                file_name=file_name,
                file_bytes=file_bytes,
                mime_type=detection.mime_type,
            )
            fallback.fallback_used = True
            fallback.warnings = extraction.warnings
            extraction = fallback

        await _notify_progress(on_progress, 90)
        return detection, extraction

    if detection.detected_format == DetectedFormat.DOCX:
        await _notify_progress(on_progress, 50)
        extraction = await asyncio.to_thread(
            _extract_docx_document,
            file_name=file_name,
            file_bytes=file_bytes,
            mime_type=detection.mime_type,
        )
        await _notify_progress(on_progress, 90)
        return detection, extraction

    if detection.detected_format == DetectedFormat.PPTX:
        await _notify_progress(on_progress, 50)
        extraction = await _extract_presentation_with_llamaparse(
            file_name=file_name,
            file_bytes=file_bytes,
            mime_type=detection.mime_type,
        )
        await _notify_progress(on_progress, 90)
        return detection, extraction

    if detection.detected_format == DetectedFormat.IMAGE_ONLY:
        await _notify_progress(on_progress, 50)
        extraction = await asyncio.to_thread(
            _extract_image_only_document,
            file_name=file_name,
            file_bytes=file_bytes,
            mime_type=detection.mime_type,
        )
        await _notify_progress(on_progress, 90)
        return detection, extraction
    raise RuntimeError(f"No extraction provider is configured for {detection.detected_format.value}")


def _use_mineru_provider() -> bool:
    provider = get_settings().extraction_provider.strip().lower()
    if provider not in {"mineru", "legacy"}:
        raise RuntimeError("EXTRACTION_PROVIDER must be either 'mineru' or 'legacy'")
    return provider == "mineru"


async def _extract_pdf_with_llamaparse(
    *,
    file_name: str,
    file_bytes: bytes,
    mime_type: str,
) -> ExtractionResult:
    settings = get_settings()
    if not settings.llamaparse_key:
        raise RuntimeError("LLAMAPARSE_KEY must be set before PDF extraction can run")

    parser = LlamaParse(
        api_key=settings.llamaparse_key,
        result_type="markdown",
        split_by_page=False,
        verbose=False,
        show_progress=False,
        save_images=True,
        language="en",
    )
    extra_info = {"file_name": file_name}
    raw_results = await _retry_llamaparse_call(parser.aparse, file_bytes, extra_info=extra_info)
    job_results = raw_results if isinstance(raw_results, list) else [raw_results]

    pages: list[ExtractedPage] = []
    images: list[ExtractedImage] = []

    for job_result in job_results:
        for page in job_result.pages:
            page_number = page.page + 1
            has_tables = any(item.type == "table" for item in page.items)
            has_images = bool(page.images)
            text = page.text or ""
            markdown = page.md or text
            pages.append(
                ExtractedPage(
                    page_number=page_number,
                    text=text,
                    markdown=markdown,
                    char_count=len(text),
                    has_tables=has_tables,
                    has_images=has_images,
                )
            )
            for image in page.images:
                image_bytes = await _retry_llamaparse_call(job_result.aget_image_data, image.name)
                upload_result = upload_bytes_to_supabase_storage(
                    payload=image_bytes,
                    filename=image.name,
                    prefix="extractions/images",
                    content_type=_infer_mime_type(image.name, image_bytes),
                )
                images.append(
                    ExtractedImage(
                        page_number=page_number,
                        bounding_box=BoundingBox(
                            x=image.x,
                            y=image.y,
                            w=image.width,
                            h=image.height,
                        ),
                        storage_path=upload_result["storage_path"],
                        signed_url=upload_result["signed_url"],
                        mime_type=upload_result["mime_type"],
                    )
                )

    return _build_extraction_result(
        detected_format=DetectedFormat.PDF,
        mime_type=mime_type,
        parser_name="llamaparse",
        pages=pages,
        images=images,
    )


async def _extract_presentation_with_llamaparse(
    *,
    file_name: str,
    file_bytes: bytes,
    mime_type: str,
) -> ExtractionResult:
    settings = get_settings()
    if not settings.llamaparse_key:
        raise RuntimeError("LLAMAPARSE_KEY must be set before PPTX extraction can run")

    parser = LlamaParse(
        api_key=settings.llamaparse_key,
        result_type="markdown",
        split_by_page=False,
        verbose=False,
        show_progress=False,
        save_images=True,
        language="en",
    )
    extra_info = {"file_name": file_name}
    raw_results = await _retry_llamaparse_call(parser.aparse, file_bytes, extra_info=extra_info)
    job_results = raw_results if isinstance(raw_results, list) else [raw_results]

    pages: list[ExtractedPage] = []
    images: list[ExtractedImage] = []

    for job_result in job_results:
        for page in job_result.pages:
            page_number = page.page + 1
            pages.append(
                ExtractedPage(
                    page_number=page_number,
                    text=page.text or "",
                    markdown=page.md or page.text or "",
                    char_count=len(page.text or ""),
                    has_tables=any(item.type == "table" for item in page.items),
                    has_images=bool(page.images),
                )
            )
            for image in page.images:
                image_bytes = await _retry_llamaparse_call(job_result.aget_image_data, image.name)
                upload_result = upload_bytes_to_supabase_storage(
                    payload=image_bytes,
                    filename=image.name,
                    prefix="extractions/images",
                    content_type=_infer_mime_type(image.name, image_bytes),
                )
                images.append(
                    ExtractedImage(
                        page_number=page_number,
                        bounding_box=BoundingBox(
                            x=image.x,
                            y=image.y,
                            w=image.width,
                            h=image.height,
                        ),
                        storage_path=upload_result["storage_path"],
                        signed_url=upload_result["signed_url"],
                        mime_type=upload_result["mime_type"],
                    )
                )

    return _build_extraction_result(
        detected_format=DetectedFormat.PPTX,
        mime_type=mime_type,
        parser_name="llamaparse",
        pages=pages,
        images=images,
    )


def _extract_docx_document(
    *,
    file_name: str,
    file_bytes: bytes,
    mime_type: str,
) -> ExtractionResult:
    document = DocxDocument(BytesIO(file_bytes))
    pages: list[ExtractedPage] = []
    blocks: list[str] = []

    has_tables = False
    for block in _iter_docx_blocks(document):
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if not text:
                continue
            formatted = _format_docx_paragraph(block, text)
            blocks.append(formatted)
        elif isinstance(block, Table):
            has_tables = True
            table_markdown = _format_docx_table(block)
            if table_markdown:
                blocks.append(table_markdown)

    page_text = "\n\n".join(blocks)
    pages.append(
        ExtractedPage(
            page_number=1,
            text=page_text,
            markdown=page_text,
            char_count=len(page_text),
            has_tables=has_tables,
            has_images=False,
        )
    )

    images = _extract_docx_images(document)
    if images and pages:
        pages[0].has_images = True

    return _build_extraction_result(
        detected_format=DetectedFormat.DOCX,
        mime_type=mime_type,
        parser_name="python-docx",
        pages=pages,
        images=images,
    )


def _extract_pdf_with_pymupdf(
    *,
    file_name: str,
    file_bytes: bytes,
    mime_type: str,
) -> ExtractionResult:
    document = pymupdf.open(stream=file_bytes, filetype="pdf")
    pages: list[ExtractedPage] = []
    images: list[ExtractedImage] = []
    try:
        for index, page in enumerate(document):
            page_number = index + 1
            text = page.get_text("text", sort=True)
            page_dict = page.get_text("dict", sort=True)
            has_images = False
            has_tables = False

            if hasattr(page, "find_tables"):
                try:
                    tables = page.find_tables()
                    has_tables = bool(getattr(tables, "tables", []))
                except Exception:
                    has_tables = False

            for block in page_dict.get("blocks", []):
                if block.get("type") != 1 or not block.get("image"):
                    continue
                has_images = True
                bbox = block.get("bbox", (None, None, None, None))
                image_ext = block.get("ext") or "png"
                filename = f"{Path(file_name).stem}-page-{page_number}-{len(images) + 1}.{image_ext}"
                image_bytes = block["image"]
                upload_result = upload_bytes_to_supabase_storage(
                    payload=image_bytes,
                    filename=filename,
                    prefix="extractions/images",
                    content_type=_infer_mime_type(filename, image_bytes),
                )
                images.append(
                    ExtractedImage(
                        page_number=page_number,
                        bounding_box=BoundingBox(
                            x=bbox[0],
                            y=bbox[1],
                            w=(bbox[2] - bbox[0]) if bbox[0] is not None and bbox[2] is not None else None,
                            h=(bbox[3] - bbox[1]) if bbox[1] is not None and bbox[3] is not None else None,
                        ),
                        storage_path=upload_result["storage_path"],
                        signed_url=upload_result["signed_url"],
                        mime_type=upload_result["mime_type"],
                    )
                )

            pages.append(
                ExtractedPage(
                    page_number=page_number,
                    text=text,
                    markdown=text,
                    char_count=len(text),
                    has_tables=has_tables,
                    has_images=has_images,
                )
            )
    finally:
        document.close()

    return _build_extraction_result(
        detected_format=DetectedFormat.PDF,
        mime_type=mime_type,
        parser_name="pymupdf",
        pages=pages,
        images=images,
    )


def _extract_image_only_document(
    *,
    file_name: str,
    file_bytes: bytes,
    mime_type: str,
) -> ExtractionResult:
    with Image.open(BytesIO(file_bytes)) as image:
        width, height = image.size

    upload_result = upload_bytes_to_supabase_storage(
        payload=file_bytes,
        filename=file_name,
        prefix="extractions/images",
        content_type=mime_type,
    )
    extracted_image = ExtractedImage(
        page_number=1,
        bounding_box=BoundingBox(x=0, y=0, w=float(width), h=float(height)),
        storage_path=upload_result["storage_path"],
        signed_url=upload_result["signed_url"],
        mime_type=upload_result["mime_type"],
    )

    return _build_extraction_result(
        detected_format=DetectedFormat.IMAGE_ONLY,
        mime_type=mime_type,
        parser_name="python-magic",
        pages=[
            ExtractedPage(
                page_number=1,
                text="",
                markdown="",
                char_count=0,
                has_tables=False,
                has_images=True,
            )
        ],
        images=[extracted_image],
    )


def _extract_url_reference(detection: FormatDetectionResult) -> ExtractionResult:
    text = detection.detected_url or ""
    return _build_extraction_result(
        detected_format=DetectedFormat.URL,
        mime_type=detection.mime_type,
        parser_name="python-magic",
        pages=[
            ExtractedPage(
                page_number=1,
                text=text,
                markdown=text,
                char_count=len(text),
                has_tables=False,
                has_images=False,
            )
        ],
        images=[],
        source_url=text or None,
    )


def _build_extraction_result(
    *,
    detected_format: DetectedFormat,
    mime_type: str,
    parser_name: str,
    pages: list[ExtractedPage],
    images: list[ExtractedImage],
    source_url: str | None = None,
) -> ExtractionResult:
    quality = evaluate_extraction_quality(
        pages,
        has_tables_detected=any(page.has_tables for page in pages),
        has_images_detected=bool(images),
    )
    structured_text = "\n\n".join(
        f"[[PAGE {page.page_number}]]\n{page.markdown or page.text}" for page in pages
    )
    return ExtractionResult(
        detected_format=detected_format,
        mime_type=mime_type,
        parser=parser_name,
        pages=pages,
        structured_text=structured_text,
        images=images,
        quality=quality,
        source_url=source_url,
    )


async def _retry_llamaparse_call(func, *args, **kwargs):
    delay = 2
    attempts = 4
    for attempt in range(1, attempts + 1):
        try:
            return await func(*args, **kwargs)
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            if status_code not in {429, 500, 502, 503, 504} or attempt == attempts:
                raise
        except Exception as exc:
            message = str(exc).lower()
            if "429" not in message and "rate limit" not in message:
                raise
            if attempt == attempts:
                raise
        await asyncio.sleep(delay)
        delay *= 2


def _iter_docx_blocks(parent: DocxDocumentType):
    parent_element = parent.element.body
    for child in parent_element.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, parent)
        elif isinstance(child, CT_Tbl):
            yield Table(child, parent)


def _format_docx_paragraph(paragraph: Paragraph, text: str) -> str:
    style_name = paragraph.style.name if paragraph.style is not None else ""
    if style_name == "Title":
        return f"# {text}"
    if style_name.startswith("Heading "):
        suffix = style_name.removeprefix("Heading ").strip()
        if suffix.isdigit():
            level = min(int(suffix), 6)
            return f"{'#' * level} {text}"
    return text


def _format_docx_table(table: Table) -> str:
    rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
    rows = [row for row in rows if any(cell for cell in row)]
    if not rows:
        return ""

    column_count = max(len(row) for row in rows)
    normalized_rows = [row + [""] * (column_count - len(row)) for row in rows]
    header = normalized_rows[0]
    separator = ["---"] * column_count
    body = normalized_rows[1:] or [[""] * column_count]

    markdown_rows = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    markdown_rows.extend("| " + " | ".join(row) + " |" for row in body)
    return "\n".join(markdown_rows)


def _extract_docx_images(document: DocxDocumentType) -> list[ExtractedImage]:
    rel_ids: dict[str, bytes] = {}
    for blip in document.part.element.xpath(".//a:blip"):
        rel_id = blip.get(qn("r:embed"))
        if not rel_id or rel_id in rel_ids:
            continue
        rel_ids[rel_id] = document.part.related_parts[rel_id].blob

    images: list[ExtractedImage] = []
    for rel_id, blob in rel_ids.items():
        related_part = document.part.related_parts[rel_id]
        extension = mimetypes.guess_extension(related_part.content_type) or ".bin"
        filename = f"docx-image-{hashlib.sha1(blob).hexdigest()[:12]}{extension}"
        upload_result = upload_bytes_to_supabase_storage(
            payload=blob,
            filename=filename,
            prefix="extractions/images",
            content_type=related_part.content_type,
        )
        images.append(
            ExtractedImage(
                page_number=1,
                bounding_box=None,
                storage_path=upload_result["storage_path"],
                signed_url=upload_result["signed_url"],
                mime_type=upload_result["mime_type"],
            )
        )
    return images


def _infer_mime_type(filename: str, payload: bytes) -> str:
    guessed, _ = mimetypes.guess_type(filename)
    if guessed:
        return guessed
    try:
        return magic.from_buffer(payload[:4096], mime=True)
    except Exception:
        return "application/octet-stream"


async def _notify_progress(callback: ProgressCallback | None, progress: int) -> None:
    if callback is not None:
        await callback(progress)


async def _notify_warning(callback: WarningCallback | None, message: str) -> None:
    if callback is not None:
        await callback(message)
