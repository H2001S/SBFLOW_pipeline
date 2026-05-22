import asyncio
import json
import mimetypes
import re
import tempfile
import zipfile
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from typing import Any, Awaitable, Callable
from urllib.parse import urljoin

import httpx

from models.document import (
    DocumentStructureBlock,
    DocumentStructureBoundingBox,
    DocumentStructureHeading,
    DocumentStructureManifest,
    DocumentStructurePage,
)
from models.extraction import (
    BoundingBox,
    DetectedFormat,
    ExtractedImage,
    ExtractedPage,
    ExtractionResult,
)
from services.quality import evaluate_extraction_quality
from services.storage import upload_bytes_to_supabase_storage
from utils.config import Settings, get_settings


ProgressCallback = Callable[[int], Awaitable[None]]


MINERU_SUPPORTED_FORMATS = {
    DetectedFormat.PDF,
    DetectedFormat.DOCX,
    DetectedFormat.PPTX,
    DetectedFormat.XLSX,
    DetectedFormat.IMAGE_ONLY,
}


def mineru_supports_format(detected_format: DetectedFormat) -> bool:
    return detected_format in MINERU_SUPPORTED_FORMATS


async def extract_with_mineru(
    *,
    file_name: str,
    file_bytes: bytes,
    mime_type: str,
    detected_format: DetectedFormat,
    on_progress: ProgressCallback | None = None,
) -> ExtractionResult:
    settings = get_settings()
    if not settings.mineru_api_url:
        raise RuntimeError("MINERU_API_URL must be set before MinerU extraction can run")

    timeout_seconds = max(float(settings.mineru_timeout_seconds), 30.0)
    timeout = httpx.Timeout(timeout_seconds, connect=min(timeout_seconds, 30.0))
    base_url = settings.mineru_api_url.rstrip("/")
    poll_interval = max(float(settings.mineru_poll_interval_seconds), 0.25)

    await _notify_progress(on_progress, 35)
    submit_payload = await asyncio.to_thread(
        _submit_mineru_task_sync,
        base_url,
        timeout,
        settings,
        file_name,
        file_bytes,
        mime_type,
    )
    status_url = _absolute_url(base_url, submit_payload.get("status_url"))
    result_url = _absolute_url(base_url, submit_payload.get("result_url"))
    task_id = submit_payload.get("task_id")
    if not status_url or not result_url or not isinstance(task_id, str):
        raise RuntimeError("MinerU returned an invalid task submission payload")

    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        await _notify_progress(on_progress, 45)
        await _wait_for_completion(
            client,
            status_url=status_url,
            poll_interval=poll_interval,
            timeout_seconds=timeout_seconds,
            on_progress=on_progress,
        )

        await _notify_progress(on_progress, 80)
        result_response = await client.get(result_url)
        result_response.raise_for_status()
        content_type = result_response.headers.get("content-type", "")
        if "application/zip" not in content_type:
            raise RuntimeError(
                f"MinerU task {task_id} returned unexpected content type: {content_type or 'unknown'}"
            )

    with tempfile.TemporaryDirectory(prefix="mineru_result_") as tmp_dir:
        temp_root = Path(tmp_dir)
        zip_path = temp_root / "result.zip"
        extract_root = temp_root / "result"
        zip_path.write_bytes(result_response.content)
        _safe_extract_zip(zip_path, extract_root)
        await _notify_progress(on_progress, 90)
        return _normalize_mineru_output(
            extract_root=extract_root,
            mime_type=mime_type,
            detected_format=detected_format,
            parser_name=f"mineru:{settings.mineru_backend}",
        )


def _submit_mineru_task_sync(
    base_url: str,
    timeout: httpx.Timeout,
    settings: Settings,
    file_name: str,
    file_bytes: bytes,
    mime_type: str,
) -> dict[str, Any]:
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        response = client.post(
            _build_endpoint(base_url, "/tasks"),
            data=_build_form_data(settings),
            files=[
                (
                    "files",
                    (
                        file_name,
                        file_bytes,
                        mime_type or mimetypes.guess_type(file_name)[0] or "application/octet-stream",
                    ),
                )
            ],
        )
        response.raise_for_status()
        return response.json()


def _build_form_data(settings: Settings) -> dict[str, str | list[str]]:
    return {
        "lang_list": _parse_mineru_langs(settings.mineru_langs),
        "backend": settings.mineru_backend,
        "parse_method": settings.mineru_parse_method,
        "formula_enable": str(settings.mineru_formula_enable).lower(),
        "table_enable": str(settings.mineru_table_enable).lower(),
        "return_md": "true",
        "return_middle_json": "true",
        "return_model_output": "false",
        "return_content_list": "true",
        "return_images": "true",
        "response_format_zip": "true",
        "return_original_file": "false",
        "start_page_id": "0",
        "end_page_id": "99999",
    }


def _parse_mineru_langs(raw_langs: str) -> list[str]:
    langs = [lang.strip() for lang in raw_langs.split(",") if lang.strip()]
    return langs or ["en"]


def _build_endpoint(base_url: str, path: str) -> str:
    return urljoin(f"{base_url}/", path.lstrip("/"))


def _absolute_url(base_url: str, value: Any) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    if value.startswith(("http://", "https://")):
        return value
    return _build_endpoint(base_url, value)


async def _wait_for_completion(
    client: httpx.AsyncClient,
    *,
    status_url: str,
    poll_interval: float,
    timeout_seconds: float,
    on_progress: ProgressCallback | None = None,
) -> None:
    deadline = asyncio.get_running_loop().time() + timeout_seconds
    while asyncio.get_running_loop().time() < deadline:
        response = await client.get(status_url)
        response.raise_for_status()
        payload = response.json()
        status = payload.get("status")
        if status == "completed":
            return
        if status == "pending":
            await _notify_progress(on_progress, 55)
            await asyncio.sleep(poll_interval)
            continue
        if status == "processing":
            await _notify_progress(on_progress, 70)
            await asyncio.sleep(poll_interval)
            continue
        raise RuntimeError(
            "MinerU task failed: " + json.dumps(payload, ensure_ascii=False)
        )
    raise RuntimeError("Timed out waiting for MinerU task result")


def _safe_extract_zip(zip_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_root = output_dir.resolve()

    with zipfile.ZipFile(zip_path, "r") as archive:
        for member in archive.infolist():
            member_path = PurePosixPath(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise RuntimeError(f"Unsafe ZIP entry from MinerU: {member.filename}")
            target_path = (output_root / Path(*member_path.parts)).resolve()
            if target_path != output_root and output_root not in target_path.parents:
                raise RuntimeError(f"Unsafe ZIP entry from MinerU: {member.filename}")
            if member.is_dir():
                target_path.mkdir(parents=True, exist_ok=True)
                continue
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member, "r") as source, open(target_path, "wb") as handle:
                handle.write(source.read())


def _normalize_mineru_output(
    *,
    extract_root: Path,
    mime_type: str,
    detected_format: DetectedFormat,
    parser_name: str,
) -> ExtractionResult:
    content_list_v2_path = _find_single_file(extract_root, "*_content_list_v2.json")
    if content_list_v2_path is None:
        raise RuntimeError("MinerU result ZIP did not include a content_list_v2 JSON file")

    page_blocks = json.loads(content_list_v2_path.read_text(encoding="utf-8"))
    if not isinstance(page_blocks, list):
        raise RuntimeError("MinerU content_list_v2 payload was not a page-grouped list")

    pages: list[ExtractedPage] = []
    images: list[ExtractedImage] = []
    uploaded_assets: dict[str, dict[str, str | None]] = {}
    manifest_pages: list[DocumentStructurePage] = []
    manifest_headings: list[DocumentStructureHeading] = []
    block_type_counts: dict[str, int] = {}
    heading_stack: list[str] = []
    total_blocks = 0
    total_chars = 0
    table_count = 0
    image_count = 0

    for page_index, blocks in enumerate(page_blocks):
        if not isinstance(blocks, list):
            continue

        page_number = page_index + 1
        markdown_blocks: list[str] = []
        text_blocks: list[str] = []
        has_tables = False
        has_images = False
        manifest_blocks: list[DocumentStructureBlock] = []
        page_heading_titles: list[str] = []
        page_char_count = 0

        for block_index, block in enumerate(blocks):
            if not isinstance(block, dict):
                continue
            block_type = str(block.get("type") or "")
            rendered = _render_block(block)
            if rendered.markdown:
                markdown_blocks.append(rendered.markdown)
            if rendered.text:
                text_blocks.append(rendered.text)
            has_tables = has_tables or rendered.has_table
            has_images = has_images or rendered.has_image
            manifest_block = _build_structure_block(
                block=block,
                block_index=block_index,
                block_type=block_type,
                page_number=page_number,
                rendered=rendered,
                heading_stack=heading_stack,
            )
            if manifest_block is not None:
                if manifest_block.heading_level is not None and manifest_block.text_preview:
                    heading_stack = heading_stack[: max(manifest_block.heading_level - 1, 0)]
                    heading_stack.append(manifest_block.text_preview)
                    manifest_block.heading_path = heading_stack.copy()
                    page_heading_titles.append(manifest_block.text_preview)
                    manifest_headings.append(
                        DocumentStructureHeading(
                            block_id=manifest_block.block_id,
                            page_number=page_number,
                            level=manifest_block.heading_level,
                            title=manifest_block.text_preview,
                        )
                    )
                else:
                    manifest_block.heading_path = heading_stack.copy()
                manifest_blocks.append(manifest_block)
                block_type_counts[manifest_block.block_type] = (
                    block_type_counts.get(manifest_block.block_type, 0) + 1
                )
                total_blocks += 1
                total_chars += manifest_block.char_count
                page_char_count += manifest_block.char_count
                if manifest_block.has_table:
                    table_count += 1
                if manifest_block.has_image:
                    image_count += 1

            if rendered.image_relative_path is None or not rendered.has_image:
                continue

            upload_result = uploaded_assets.get(rendered.image_relative_path)
            if upload_result is None:
                asset_path = _resolve_asset_path(extract_root, rendered.image_relative_path)
                asset_bytes = asset_path.read_bytes()
                upload_result = upload_bytes_to_supabase_storage(
                    payload=asset_bytes,
                    filename=asset_path.name,
                    prefix="extractions/images",
                    content_type=mimetypes.guess_type(asset_path.name)[0] or "application/octet-stream",
                )
                uploaded_assets[rendered.image_relative_path] = upload_result

            images.append(
                ExtractedImage(
                    page_number=page_number,
                    bounding_box=_bbox_from_list(block.get("bbox")),
                    storage_path=str(upload_result["storage_path"]),
                    signed_url=upload_result.get("signed_url"),
                    mime_type=upload_result.get("mime_type"),
                    image_relative_path=rendered.image_relative_path,
                )
            )

        markdown = "\n\n".join(chunk for chunk in markdown_blocks if chunk).strip()
        text = "\n\n".join(chunk for chunk in text_blocks if chunk).strip()
        pages.append(
            ExtractedPage(
                page_number=page_number,
                text=text,
                markdown=markdown or text,
                char_count=len(text),
                has_tables=has_tables,
                has_images=has_images,
            )
        )
        manifest_pages.append(
            DocumentStructurePage(
                page_number=page_number,
                block_count=len(manifest_blocks),
                char_count=page_char_count,
                has_tables=has_tables,
                has_images=has_images,
                headings=page_heading_titles,
                blocks=manifest_blocks,
            )
        )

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
        structure_manifest=DocumentStructureManifest(
            parser=parser_name,
            detected_format=detected_format.value,
            page_count=len(manifest_pages),
            total_blocks=total_blocks,
            total_chars=total_chars,
            heading_count=len(manifest_headings),
            table_count=table_count,
            image_count=image_count,
            block_type_counts=block_type_counts,
            headings=manifest_headings,
            pages=manifest_pages,
        ),
    )


def _find_single_file(root: Path, pattern: str) -> Path | None:
    matches = sorted(root.rglob(pattern))
    if not matches:
        return None
    return matches[0]


@dataclass
class _RenderedBlock:
    text: str
    markdown: str
    has_table: bool = False
    has_image: bool = False
    image_relative_path: str | None = None
    heading_level: int | None = None


def _render_block(block: dict[str, Any]) -> _RenderedBlock:
    block_type = str(block.get("type") or "")
    content = block.get("content") or {}
    if block_type in {"page_header", "page_footer", "page_number"}:
        return _RenderedBlock(text="", markdown="")

    if block_type == "title":
        fragments = _collect_text_fragments(content.get("title_content") or content)
        text = _join_inline(fragments)
        if not text:
            return _RenderedBlock(text="", markdown="")
        level = _normalize_heading_level(content.get("level"))
        return _RenderedBlock(text=text, markdown=f"{'#' * level} {text}", heading_level=level)

    if block_type in {"paragraph", "algorithm"}:
        text = _join_inline(_collect_text_fragments(content))
        return _RenderedBlock(text=text, markdown=text)

    if block_type in {"index", "list"}:
        lines = _collect_text_fragments(content)
        markdown = "\n".join(line for line in lines if line)
        text = markdown
        return _RenderedBlock(text=text, markdown=markdown)

    if block_type == "table":
        html = ""
        if isinstance(content, dict):
            html = str(content.get("html") or "")
        markdown = _html_table_to_markdown(html)
        text = markdown
        return _RenderedBlock(text=text, markdown=markdown, has_table=True)

    if block_type == "image":
        fragments = _collect_text_fragments(content)
        text = "\n".join(fragment for fragment in fragments if fragment)
        image_relative_path = None
        if isinstance(content, dict):
            image_source = content.get("image_source") or {}
            if isinstance(image_source, dict):
                relative_path = image_source.get("path")
                if isinstance(relative_path, str) and relative_path.strip():
                    image_relative_path = relative_path.strip()
        return _RenderedBlock(
            text=text,
            markdown=text,
            has_image=True,
            image_relative_path=image_relative_path,
        )

    text = _join_inline(_collect_text_fragments(content))
    return _RenderedBlock(text=text, markdown=text)


def _normalize_heading_level(raw_level: Any) -> int:
    if not isinstance(raw_level, int):
        return 1
    return max(1, min(raw_level, 6))


def _collect_text_fragments(value: Any) -> list[str]:
    fragments: list[str] = []
    if isinstance(value, list):
        for item in value:
            fragments.extend(_collect_text_fragments(item))
        return fragments

    if isinstance(value, dict):
        for key, item in value.items():
            if key == "image_source":
                continue
            if key == "content" and isinstance(item, str):
                normalized = _normalize_inline_text(item)
                if normalized:
                    fragments.append(normalized)
                continue
            fragments.extend(_collect_text_fragments(item))
    return fragments


def _normalize_inline_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _join_inline(fragments: list[str]) -> str:
    return _normalize_inline_text(" ".join(fragment for fragment in fragments if fragment))


def _resolve_asset_path(extract_root: Path, relative_path: str) -> Path:
    relative_name = Path(relative_path).name
    exact_matches = sorted(path for path in extract_root.rglob(relative_name) if path.is_file())
    if exact_matches:
        return exact_matches[0]
    raise RuntimeError(f"MinerU referenced missing asset: {relative_path}")


def _build_structure_block(
    *,
    block: dict[str, Any],
    block_index: int,
    block_type: str,
    page_number: int,
    rendered: _RenderedBlock,
    heading_stack: list[str],
) -> DocumentStructureBlock | None:
    if block_type in {"page_header", "page_footer", "page_number"}:
        return None

    preview = _truncate_manifest_preview(rendered.text)
    char_count = len(rendered.text)
    if not preview and not rendered.has_table and not rendered.has_image and block_type != "title":
        return None

    return DocumentStructureBlock(
        block_id=f"p{page_number}-b{block_index}",
        page_number=page_number,
        block_index=block_index,
        block_type=block_type or "content",
        structural_role=_derive_structural_role(block_type, rendered.text),
        semantic_role=_derive_semantic_role(
            block_type=block_type,
            text=rendered.text,
            heading_level=rendered.heading_level,
            has_table=rendered.has_table,
            has_image=rendered.has_image,
        ),
        heading_level=rendered.heading_level,
        heading_path=heading_stack.copy(),
        text_preview=preview,
        text=rendered.text,
        char_count=char_count,
        has_table=rendered.has_table,
        has_image=rendered.has_image,
        bbox=_structure_bbox_from_list(block.get("bbox")),
        image_relative_path=rendered.image_relative_path,
    )


def _derive_structural_role(block_type: str, text: str) -> str:
    normalized = text.lstrip()
    if block_type == "title":
        return "heading"
    if block_type == "table":
        return "table"
    if block_type == "image":
        return "image"
    if block_type in {"index", "list"}:
        return "procedure" if _looks_like_procedure(normalized) else "list"
    if block_type in {"paragraph", "algorithm"}:
        return "procedure" if _looks_like_procedure(normalized) else "paragraph"
    return block_type or "content"


def _derive_semantic_role(
    *,
    block_type: str,
    text: str,
    heading_level: int | None,
    has_table: bool,
    has_image: bool,
) -> str:
    normalized = text.strip()
    lowered = normalized.lower()

    if has_table:
        return "table"
    if has_image:
        return "figure"
    if block_type == "title":
        if _is_faq_question_text(normalized):
            return "faq_question"
        if _looks_like_step_heading(normalized):
            return "step_heading"
        if _is_warning_like(lowered):
            return "warning_heading"
        if _is_tip_like(lowered):
            return "tip_heading"
        if _is_note_like(lowered):
            return "note_heading"
        if _looks_like_clause_heading(normalized, heading_level):
            return "clause_heading"
        return "heading"
    if _is_faq_question_text(normalized):
        return "faq_question"
    if _looks_like_answer_text(normalized):
        return "faq_answer"
    if _is_warning_like(lowered):
        return "warning"
    if _is_tip_like(lowered):
        return "tip"
    if _is_note_like(lowered):
        return "note"
    if _looks_like_procedure(normalized):
        return "procedure_step"
    if block_type in {"index", "list"}:
        return "list_group"
    if block_type in {"paragraph", "algorithm"}:
        return "paragraph"
    return block_type or "content"


def _looks_like_procedure(text: str) -> bool:
    normalized = text.lower().strip()
    if not normalized:
        return False
    return bool(
        re.match(r"^(step\s+\d+[:.)\s]|[0-9]+[.)]\s+|[0-9]+\s*[:.-]\s+)", normalized)
    )


def _looks_like_step_heading(text: str) -> bool:
    normalized = text.strip()
    if not normalized:
        return False
    if re.match(r"^[0-9]+(\.[0-9]+)+", normalized):
        return False
    return bool(re.match(r"^[0-9]+[.)]?\s+[A-Za-z]", normalized))


def _looks_like_clause_heading(text: str, heading_level: int | None) -> bool:
    normalized = text.strip()
    if not normalized or heading_level is None:
        return False
    return bool(re.match(r"^(article|section|clause)\b", normalized.lower()))


def _is_faq_question_text(text: str) -> bool:
    normalized = text.strip()
    if not normalized:
        return False
    return normalized.endswith("?") or bool(re.match(r"^q[0-9]+\.", normalized.lower()))


def _looks_like_answer_text(text: str) -> bool:
    normalized = text.strip().lower()
    if not normalized:
        return False
    return normalized.startswith(("a.", "answer:", "ans:"))


def _is_warning_like(text: str) -> bool:
    return text.startswith(("warning", "caution", "attention", "important"))


def _is_tip_like(text: str) -> bool:
    return text.startswith(("tip",))


def _is_note_like(text: str) -> bool:
    return text.startswith(("note", "notes", "remark", "remarks", "disclaimer"))


def _truncate_manifest_preview(text: str, limit: int = 180) -> str:
    normalized = _normalize_inline_text(text)
    if len(normalized) <= limit:
        return normalized
    truncated = normalized[:limit].rsplit(" ", 1)[0].strip()
    if not truncated:
        truncated = normalized[:limit].strip()
    return f"{truncated}..."


def _structure_bbox_from_list(raw_bbox: Any) -> DocumentStructureBoundingBox | None:
    if not isinstance(raw_bbox, list) or len(raw_bbox) != 4:
        return None
    x1, y1, x2, y2 = raw_bbox
    if not all(isinstance(value, (int, float)) for value in raw_bbox):
        return None
    return DocumentStructureBoundingBox(
        x=float(x1),
        y=float(y1),
        w=float(x2 - x1),
        h=float(y2 - y1),
    )


def _bbox_from_list(raw_bbox: Any) -> BoundingBox | None:
    if not isinstance(raw_bbox, list) or len(raw_bbox) != 4:
        return None
    x1, y1, x2, y2 = raw_bbox
    if not all(isinstance(value, (int, float)) for value in raw_bbox):
        return None
    return BoundingBox(
        x=float(x1),
        y=float(y1),
        w=float(x2 - x1),
        h=float(y2 - y1),
    )


class _HTMLTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._current_row: list[str] | None = None
        self._current_cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self._current_row = []
        elif tag in {"td", "th"}:
            self._current_cell = []

    def handle_data(self, data: str) -> None:
        if self._current_cell is not None:
            self._current_cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"td", "th"} and self._current_row is not None and self._current_cell is not None:
            value = _normalize_inline_text("".join(self._current_cell))
            self._current_row.append(value)
            self._current_cell = None
        elif tag == "tr" and self._current_row is not None:
            if any(cell for cell in self._current_row):
                self.rows.append(self._current_row)
            self._current_row = None


def _html_table_to_markdown(html: str) -> str:
    if not html.strip():
        return ""

    parser = _HTMLTableParser()
    parser.feed(html)
    rows = parser.rows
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


async def _notify_progress(callback: ProgressCallback | None, progress: int) -> None:
    if callback is not None:
        await callback(progress)
