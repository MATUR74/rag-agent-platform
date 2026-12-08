"""Chunker: target size, overlap, atomic tables and headings."""

from __future__ import annotations

import pytest
from app.schemas.contracts import BlockType, ParsedBlock
from app.services.ingestion.chunker import chunk_blocks, estimate_tokens


def _paragraph(text: str, *, page: int = 1, section: str = "Раздел") -> ParsedBlock:
    return ParsedBlock(
        text=text,
        page_number=page,
        section_title=section,
        block_type=BlockType.PARAGRAPH,
    )


def test_estimate_tokens_is_deterministic() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd", 4.0) == 1
    assert estimate_tokens("a" * 400, 4.0) == 100


def test_empty_input_gives_no_chunks() -> None:
    assert chunk_blocks([], acl=["all"]) == []


def test_acl_is_required() -> None:
    with pytest.raises(ValueError):
        chunk_blocks([_paragraph("текст")], acl=[])


def test_overlap_must_be_smaller_than_target() -> None:
    with pytest.raises(ValueError):
        chunk_blocks([_paragraph("текст")], acl=["all"], target_tokens=100, overlap_tokens=100)


def test_paragraphs_are_packed_and_overlap_is_kept() -> None:
    paragraphs = [
        _paragraph(
            f"Предложение номер {index} описывает политику возврата средств. "
            "Клиент получает деньги в течение 14 дней."
        )
        for index in range(12)
    ]
    chunks = chunk_blocks(
        paragraphs,
        acl=["all", "support"],
        target_tokens=100,
        overlap_tokens=30,
    )
    assert len(chunks) >= 2
    assert all(chunk.content.strip() for chunk in chunks)
    assert all(chunk.acl == ["all", "support"] for chunk in chunks)
    # The tail of one chunk is repeated at the start of the next one.
    tail = chunks[0].content[-20:]
    assert tail in chunks[1].content


def test_heading_starts_a_chunk_and_sets_section() -> None:
    heading = ParsedBlock(
        text="Политика возврата",
        page_number=2,
        section_title="Политика возврата",
        block_type=BlockType.HEADING,
    )
    chunks = chunk_blocks(
        [heading, _paragraph("Деньги возвращаются за 14 дней.", page=2)],
        acl=["all"],
    )
    assert len(chunks) == 1
    assert chunks[0].section_title == "Политика возврата"
    assert chunks[0].page_number == 2
    assert chunks[0].content.startswith("Политика возврата")
    assert "14 дней" in chunks[0].content


def test_table_is_never_split() -> None:
    table_text = "| Услуга | Цена |\n| --- | --- |\n| Возврат | 100 |\n| Доставка | 200 |"
    blocks = [
        _paragraph("Вводный абзац перед таблицей."),
        ParsedBlock(
            text=table_text,
            page_number=1,
            section_title="Тарифы",
            block_type=BlockType.TABLE,
        ),
        _paragraph("Абзац после таблицы."),
    ]
    chunks = chunk_blocks(blocks, acl=["all"], target_tokens=50, overlap_tokens=10)
    containing = [chunk for chunk in chunks if "| Возврат | 100 |" in chunk.content]
    assert len(containing) == 1
    assert containing[0].content == table_text
    assert all("| Доставка | 200 |" in chunk.content for chunk in containing)


def test_oversized_paragraph_is_split_with_overlap() -> None:
    sentence = "Очень длинное предложение про возврат средств и сроки. "
    text = sentence * 120
    chunks = chunk_blocks(
        [_paragraph(text)],
        acl=["all"],
        target_tokens=100,
        overlap_tokens=20,
    )
    assert len(chunks) > 1
    assert all(len(chunk.content) <= 100 * 3.2 + 20 * 3.2 + 20 for chunk in chunks)
    assert all(chunk.content.strip() for chunk in chunks)
