from models.extraction import (
    ExtractedPage,
    ExtractionQualityMetrics,
    ExtractionQualityResult,
)


def evaluate_extraction_quality(
    pages: list[ExtractedPage],
    *,
    has_tables_detected: bool,
    has_images_detected: bool,
) -> ExtractionQualityResult:
    avg_chars_per_page = _average_chars_per_page(pages)
    garbled_char_ratio = _garbled_char_ratio(pages)
    table_integrity_score = _table_integrity_score(pages, has_tables_detected)

    density_score = min(avg_chars_per_page / 1200.0, 1.0) * 55.0
    garble_score = max(0.0, 35.0 * (1.0 - min(garbled_char_ratio, 0.35) / 0.35))
    table_score = 5.0 * table_integrity_score if has_tables_detected else 0.0
    table_penalty = (1.0 - table_integrity_score) * 25.0 if has_tables_detected else 0.0
    image_score = 5.0 if has_images_detected else 0.0
    quality_score = int(
        round(
            max(
                0.0,
                min(
                    100.0,
                    density_score + garble_score + table_score + image_score - table_penalty,
                ),
            )
        )
    )

    return ExtractionQualityResult(
        quality_score=quality_score,
        metrics=ExtractionQualityMetrics(
            avg_chars_per_page=round(avg_chars_per_page, 2),
            garbled_char_ratio=round(garbled_char_ratio, 4),
            has_tables_detected=has_tables_detected,
            has_images_detected=has_images_detected,
            table_integrity_score=round(table_integrity_score, 4),
        ),
    )


def _average_chars_per_page(pages: list[ExtractedPage]) -> float:
    if not pages:
        return 0.0
    return sum(page.char_count for page in pages) / len(pages)


def _garbled_char_ratio(pages: list[ExtractedPage]) -> float:
    text = "".join(page.text for page in pages)
    if not text:
        return 0.0

    garbled_chars = 0
    for char in text:
        if char in {"\n", "\r", "\t"}:
            continue
        if char == "\ufffd" or (not char.isprintable()):
            garbled_chars += 1
    return garbled_chars / len(text)


def _table_integrity_score(
    pages: list[ExtractedPage],
    has_tables_detected: bool,
) -> float:
    if not has_tables_detected:
        return 1.0

    table_pages = [page for page in pages if page.has_tables]
    if not table_pages:
        return 0.0

    page_scores = [_score_table_page(page) for page in table_pages]
    return sum(page_scores) / len(page_scores)


def _score_table_page(page: ExtractedPage) -> float:
    markdown = page.markdown or page.text or ""
    table_blocks = _extract_markdown_table_blocks(markdown)
    if not table_blocks:
        return 0.0

    block_scores = [_score_markdown_table_block(block) for block in table_blocks]
    return sum(block_scores) / len(block_scores)


def _extract_markdown_table_blocks(markdown: str) -> list[list[str]]:
    blocks: list[list[str]] = []
    current: list[str] = []
    for raw_line in markdown.splitlines():
        line = raw_line.strip()
        if "|" in line:
            current.append(line)
            continue
        if current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return [block for block in blocks if len(block) >= 2]


def _score_markdown_table_block(lines: list[str]) -> float:
    header = lines[0]
    separator = lines[1] if len(lines) > 1 else ""
    body = lines[2:]

    header_columns = _split_markdown_row(header)
    separator_columns = _split_markdown_row(separator)
    body_columns = [_split_markdown_row(line) for line in body]

    has_separator = _is_markdown_separator(separator_columns)
    consistent_columns = bool(header_columns) and len(header_columns) == len(separator_columns)
    if body_columns:
        consistent_columns = consistent_columns and all(
            len(columns) == len(header_columns) for columns in body_columns
        )

    non_empty_cells = 0
    total_cells = 0
    for columns in [header_columns, *body_columns]:
        total_cells += len(columns)
        non_empty_cells += sum(1 for cell in columns if cell.strip())
    non_empty_ratio = (non_empty_cells / total_cells) if total_cells else 0.0

    body_presence = 1.0 if body_columns else 0.0

    score = 0.0
    score += 0.4 if has_separator else 0.0
    score += 0.3 if consistent_columns else 0.0
    score += 0.2 * non_empty_ratio
    score += 0.1 * body_presence
    return score


def _split_markdown_row(line: str) -> list[str]:
    trimmed = line.strip().strip("|")
    if not trimmed:
        return []
    return [cell.strip() for cell in trimmed.split("|")]


def _is_markdown_separator(columns: list[str]) -> bool:
    if not columns:
        return False
    for column in columns:
        normalized = column.replace(":", "").replace("-", "").strip()
        if normalized:
            return False
        if "-" not in column:
            return False
    return True
