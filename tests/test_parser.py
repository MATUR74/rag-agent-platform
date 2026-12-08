"""Parser: pages, headings, tables, encodings and the scanned-PDF guard."""

from __future__ import annotations

import io

import pytest
from app.core.config import Settings
from app.schemas.contracts import BlockType
from app.services.ingestion.parser import (
    OcrRequiredError,
    ParserError,
    parse_document,
)


def _settings(*, ocr: bool = False) -> Settings:
    return Settings(_env_file=None, app_env="test", gemini_api_key="test", ocr_enabled=ocr)


def _text_pdf() -> bytes:
    import pymupdf as fitz

    font_path = "C:/Windows/Fonts/arial.ttf"
    document = fitz.open()
    page = document.new_page()
    page.insert_font(fontname="arial", fontfile=font_path)
    page.insert_text((72, 72), "Политика возврата", fontsize=20, fontname="arial")
    page.insert_text(
        (72, 120),
        "Деньги возвращаются в течение 14 дней.",
        fontsize=10,
        fontname="arial",
    )
    data = document.tobytes()
    document.close()
    return data


def _blank_pdf() -> bytes:
    import pymupdf as fitz

    document = fitz.open()
    document.new_page()
    data = document.tobytes()
    document.close()
    return data


def test_pdf_extracts_pages_and_headings() -> None:
    blocks = parse_document(_text_pdf(), filename="policy.pdf", settings=_settings())
    assert blocks
    assert any(block.block_type is BlockType.HEADING for block in blocks)
    assert any("14 дней" in block.text for block in blocks)
    assert all(block.page_number == 1 for block in blocks)


def test_scanned_pdf_requires_ocr() -> None:
    with pytest.raises(OcrRequiredError):
        parse_document(_blank_pdf(), filename="scan.pdf", settings=_settings(ocr=False))


def test_docx_extracts_headings_and_tables() -> None:
    from docx import Document

    document = Document()
    document.add_heading("Раздел возвратов", level=1)
    document.add_paragraph("Возврат оформляется в течение 14 дней.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Услуга"
    table.cell(0, 1).text = "Цена"
    table.cell(1, 0).text = "Возврат"
    table.cell(1, 1).text = "100"
    buffer = io.BytesIO()
    document.save(buffer)

    blocks = parse_document(buffer.getvalue(), filename="policy.docx", settings=_settings())
    assert any(block.block_type is BlockType.HEADING for block in blocks)
    tables = [block for block in blocks if block.block_type is BlockType.TABLE]
    assert len(tables) == 1
    assert "| Возврат | 100 |" in tables[0].text


def test_txt_supports_cp1251_and_markdown_headings() -> None:
    data = "# Возвраты\n\nДеньги приходят за 14 дней.\n\nВторой абзац.".encode("cp1251")
    blocks = parse_document(data, filename="policy.txt", settings=_settings())
    assert [block.block_type for block in blocks].count(BlockType.HEADING) == 1
    assert blocks[0].section_title == "Возвраты"
    assert any("14 дней" in block.text for block in blocks)


@pytest.mark.parametrize("filename", ["policy.exe", "policy", "policy.pdf.exe"])
def test_unsupported_extension_is_rejected(filename: str) -> None:
    with pytest.raises(ParserError):
        parse_document(b"data", filename=filename, settings=_settings())


def test_empty_document_is_rejected() -> None:
    with pytest.raises(ParserError):
        parse_document(b"", filename="policy.txt", settings=_settings())
