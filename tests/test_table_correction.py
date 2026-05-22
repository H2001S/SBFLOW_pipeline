"""Tests for table corruption detection and PDF page rendering."""

from __future__ import annotations

import pymupdf

from services.table_correction import detect_table_corruption, render_pdf_page_as_png


def test_detect_table_corruption_flags_column_mismatch():
    """Header has 6 columns but body rows have 5 — should be flagged."""
    table = (
        "| Col1 | Col2 | Col3 | Col4 | Col5 | Col6 |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        "| a | b | c | d | e |\n"
        "| f | g | h | i | j |\n"
    )
    assert detect_table_corruption(table, page_span=1) is True


def test_detect_table_corruption_clean_table():
    """Clean table with all cells filled, small size, single page."""
    rows = ["| A | B | C | D |"]
    rows.append("| --- | --- | --- | --- |")
    for i in range(10):
        rows.append(f"| val{i}a | val{i}b | val{i}c | val{i}d |")
    table = "\n".join(rows)
    # Should be well under 3000 chars, single page, no empty cells, columns match
    assert detect_table_corruption(table, page_span=1) is False


def test_detect_table_corruption_high_empty_rate():
    """More than 30% empty cells should be flagged."""
    rows = ["| A | B | C |"]
    rows.append("| --- | --- | --- |")
    # 5 rows x 3 cols = 15 cells; 6 empty = 40% > 30%
    rows.append("| x |  |  |")
    rows.append("|  | y |  |")
    rows.append("| z |  |  |")
    rows.append("|  |  | w |")
    rows.append("| a |  |  |")
    table = "\n".join(rows)
    assert detect_table_corruption(table, page_span=1) is True


def test_detect_table_corruption_page_span():
    """Table spanning more than 2 pages should be flagged."""
    table = (
        "| A | B |\n"
        "| --- | --- |\n"
        "| x | y |\n"
    )
    assert detect_table_corruption(table, page_span=3) is True
    assert detect_table_corruption(table, page_span=2) is False


def test_render_pdf_page_as_png_produces_valid_png():
    """Create a tiny PDF in memory and verify PNG output."""
    # Create a single-page PDF with pymupdf
    doc = pymupdf.open()
    page = doc.new_page(width=200, height=200)
    page.insert_text((50, 100), "Hello table test")
    pdf_bytes = doc.tobytes()
    doc.close()

    # Render page 1
    png_bytes = render_pdf_page_as_png(pdf_bytes, page_number=1)

    # Verify PNG magic bytes
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png_bytes) > 100  # Should be a real image, not empty
