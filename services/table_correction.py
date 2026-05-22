"""Vision-corrected table extraction.

Detects malformed tables from MinerU, renders relevant PDF pages as images,
and calls Claude Sonnet vision to produce corrected markdown tables.
"""

import copy
import logging
import re

import pymupdf

from models.document import DocumentStructureManifest

logger = logging.getLogger(__name__)

# Regex for identifier-like tokens (e.g., SRB-1-81, ABB700000003, MD-F-1.0.1)
_IDENTIFIER_RE = re.compile(r"\b[A-Z]{2,}-?[A-Z0-9]+(?:-[A-Z0-9]+)+\b")


def detect_table_corruption(table_markdown: str, page_span: int) -> bool:
    """Return True if the markdown table shows corruption signs."""
    try:
        # Condition c: page_span > 2
        if page_span > 2:
            return True

        # Condition b: char_count > 3000
        if len(table_markdown) > 3000:
            return True

        # Parse table rows
        lines = [
            line.strip()
            for line in table_markdown.strip().splitlines()
            if line.strip().startswith("|")
        ]

        if len(lines) < 3:
            # Need at least header, separator, one body row
            return True

        # Find separator line
        sep_idx = None
        for i, line in enumerate(lines):
            stripped_cells = [c.strip() for c in line.split("|")[1:-1]]
            if all(re.match(r"^[-:]+$", cell) for cell in stripped_cells if cell):
                sep_idx = i
                break

        if sep_idx is None:
            # No separator found — malformed
            return True

        # Header is line before separator
        header_line = lines[sep_idx - 1] if sep_idx > 0 else lines[0]
        header_cols = [c for c in header_line.split("|")[1:-1]]
        header_count = len(header_cols)

        # Body rows are after separator
        body_lines = lines[sep_idx + 1:]
        if not body_lines:
            return True

        # Condition a: header column count != body column count
        for body_line in body_lines:
            body_cols = [c for c in body_line.split("|")[1:-1]]
            if len(body_cols) != header_count:
                return True

        # Condition d: more than 30% of body cells are empty
        total_cells = 0
        empty_cells = 0
        for body_line in body_lines:
            cells = [c.strip() for c in body_line.split("|")[1:-1]]
            total_cells += len(cells)
            empty_cells += sum(1 for c in cells if c == "")

        if total_cells > 0 and (empty_cells / total_cells) > 0.30:
            return True

        return False

    except Exception:
        # If parsing fails, treat as corrupted to be safe
        return True


def render_pdf_page_as_png(file_bytes: bytes, page_number: int, dpi: int = 150) -> bytes:
    """Render a 1-indexed PDF page as PNG bytes using PyMuPDF."""
    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    try:
        page = doc[page_number - 1]  # PyMuPDF is 0-indexed
        zoom = dpi / 72.0
        mat = pymupdf.Matrix(zoom, zoom)
        pixmap = page.get_pixmap(matrix=mat)
        return pixmap.tobytes("png")
    finally:
        doc.close()


def _validate_correction(
    original_markdown: str,
    corrected_markdown: str,
) -> bool:
    """Validate that a corrected table is acceptable."""
    # Must contain markdown table lines
    corrected_table_lines = [
        line for line in corrected_markdown.splitlines()
        if line.strip().startswith("|")
    ]
    if not corrected_table_lines:
        return False

    # Count original body rows
    original_lines = [
        line for line in original_markdown.splitlines()
        if line.strip().startswith("|")
    ]
    original_sep_idx = None
    for i, line in enumerate(original_lines):
        cells = [c.strip() for c in line.split("|")[1:-1]]
        if all(re.match(r"^[-:]+$", cell) for cell in cells if cell):
            original_sep_idx = i
            break

    original_body_count = (
        len(original_lines) - original_sep_idx - 1
        if original_sep_idx is not None
        else len(original_lines) - 2
    )

    # Count corrected body rows
    corrected_sep_idx = None
    for i, line in enumerate(corrected_table_lines):
        cells = [c.strip() for c in line.split("|")[1:-1]]
        if all(re.match(r"^[-:]+$", cell) for cell in cells if cell):
            corrected_sep_idx = i
            break

    corrected_body_count = (
        len(corrected_table_lines) - corrected_sep_idx - 1
        if corrected_sep_idx is not None
        else len(corrected_table_lines) - 2
    )

    # Row count sanity: between 50% and 150% of original
    if original_body_count > 0:
        ratio = corrected_body_count / original_body_count
        if ratio < 0.5 or ratio > 1.5:
            logger.debug(
                "Correction rejected: row count ratio %.2f (orig=%d, corrected=%d)",
                ratio, original_body_count, corrected_body_count,
            )
            return False

    # Column header count must match (if detectable)
    if original_sep_idx is not None and original_sep_idx > 0:
        orig_header_cols = len(original_lines[original_sep_idx - 1].split("|")[1:-1])
        if corrected_sep_idx is not None and corrected_sep_idx > 0:
            corr_header_cols = len(corrected_table_lines[corrected_sep_idx - 1].split("|")[1:-1])
            if orig_header_cols != corr_header_cols:
                logger.debug(
                    "Correction rejected: column count mismatch (orig=%d, corrected=%d)",
                    orig_header_cols, corr_header_cols,
                )
                return False

    # All identifier-like tokens must be preserved
    original_identifiers = set(_IDENTIFIER_RE.findall(original_markdown))
    if original_identifiers:
        corrected_text = corrected_markdown
        missing = original_identifiers - set(_IDENTIFIER_RE.findall(corrected_text))
        if missing:
            logger.debug("Correction rejected: missing identifiers %s", missing)
            return False

    return True


def _extract_table_from_response(response_text: str) -> str | None:
    """Extract markdown table from model response, stripping preamble."""
    if not response_text or not response_text.strip():
        return None

    lines = response_text.strip().splitlines()

    # Find first line containing |
    start_idx = None
    for i, line in enumerate(lines):
        if "|" in line:
            start_idx = i
            break

    if start_idx is None:
        return None

    # Collect table lines from start_idx
    table_lines = []
    for line in lines[start_idx:]:
        if "|" in line:
            table_lines.append(line)
        elif table_lines:
            # Stop at first non-table line after table started
            break

    return "\n".join(table_lines) if table_lines else None


async def correct_tables_in_manifest(
    *,
    manifest: DocumentStructureManifest,
    file_bytes: bytes,
) -> DocumentStructureManifest:
    """Iterate manifest blocks; correct corrupted tables using vision."""
    if not file_bytes:
        logger.warning("No file_bytes provided, skipping table correction")
        return manifest

    # Deep copy to avoid mutating input
    manifest = copy.deepcopy(manifest)

    from services.claude import correct_table

    corrections_applied = 0

    for page in manifest.pages:
        for block in page.blocks:
            if not block.has_table or not block.text:
                continue

            try:
                # Determine page span (single block = 1 page)
                page_span = 1
                page_start = block.page_number
                page_end = block.page_number

                if not detect_table_corruption(block.text, page_span):
                    continue

                logger.info(
                    "Table corruption detected in block %s (page %d, %d chars)",
                    block.block_id, block.page_number, block.char_count,
                )

                # Render page(s) as PNG
                page_images: list[bytes] = []
                pages_to_render = list(range(page_start, page_end + 1))

                if len(pages_to_render) > 10:
                    logger.warning(
                        "Table spans %d pages (block %s), skipping correction",
                        len(pages_to_render), block.block_id,
                    )
                    continue

                for pn in pages_to_render:
                    try:
                        png_bytes = render_pdf_page_as_png(file_bytes, pn)
                        page_images.append(png_bytes)
                    except Exception as render_exc:
                        logger.warning(
                            "Failed to render page %d for table correction: %s",
                            pn, render_exc,
                        )
                        break

                if not page_images:
                    continue

                # Call vision for correction
                corrected = await correct_table(
                    malformed_markdown=block.text,
                    page_images=page_images,
                    page_start=page_start,
                    page_end=page_end,
                )

                if corrected is None:
                    logger.debug("Vision returned no correction for block %s", block.block_id)
                    continue

                # Validate correction
                if _validate_correction(block.text, corrected):
                    block.text = corrected
                    block.text_preview = corrected[:200]
                    block.char_count = len(corrected)
                    corrections_applied += 1
                    logger.info("Table corrected for block %s", block.block_id)
                else:
                    logger.debug("Correction validation failed for block %s", block.block_id)

            except Exception as exc:
                logger.warning(
                    "Table correction failed for block %s, keeping original: %s",
                    block.block_id, exc,
                )
                continue

    if corrections_applied:
        logger.info("Table correction complete — %d tables corrected", corrections_applied)
    else:
        logger.info("No tables required correction")

    return manifest
