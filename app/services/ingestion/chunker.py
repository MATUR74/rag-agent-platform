"""Token-aware chunking.

Token counts are estimated from characters with an explicit coefficient
(``CHUNK_CHARS_PER_TOKEN``, default 3.2 for Russian text). The coefficient is a
documented approximation: it keeps the chunker dependency-free and deterministic.
"""

from __future__ import annotations

import math

from app.schemas.contracts import BlockType, ChunkDraft, ParsedBlock


def estimate_tokens(text: str, chars_per_token: float = 3.2) -> int:
    """Approximate the number of model tokens in ``text``."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / max(chars_per_token, 0.1)))


def _tail_for_overlap(text: str, overlap_chars: int) -> str:
    """Return a tail of ``text`` cut at a sentence or word boundary."""
    if overlap_chars <= 0 or not text:
        return ""
    tail = text[-overlap_chars:]
    for separator in (". ", "! ", "? ", "\n", " "):
        index = tail.find(separator)
        if index != -1:
            candidate = tail[index + len(separator) :].strip()
            if candidate:
                return candidate
    return tail.strip()


def _split_long_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split an oversized paragraph into overlapping pieces on sentence edges."""
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            window = text[start:end]
            cut = max(
                window.rfind(". "),
                window.rfind("! "),
                window.rfind("? "),
                window.rfind("\n"),
            )
            if cut >= max_chars // 2:
                end = start + cut + 1
            else:
                space = window.rfind(" ")
                if space >= max_chars // 2:
                    end = start + space
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap_chars, start + 1)
    return pieces


def chunk_blocks(
    blocks: list[ParsedBlock],
    *,
    acl: list[str],
    target_tokens: int = 800,
    overlap_tokens: int = 120,
    chars_per_token: float = 3.2,
) -> list[ChunkDraft]:
    """Pack parsed blocks into chunks of ``target_tokens`` with overlap.

    - Tables stay intact: a table is always its own chunk and never split.
    - Headings start a chunk and become its ``section_title``.
    - Paragraphs are packed up to the target; overlap repeats the tail of the
      previous chunk so a fact cut at the boundary is not lost.
    """
    if not acl:
        raise ValueError("ACL must contain at least one role")
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")
    if overlap_tokens >= target_tokens:
        raise ValueError("overlap_tokens must be smaller than target_tokens")

    target_chars = max(1, int(target_tokens * chars_per_token))
    overlap_chars = max(0, int(overlap_tokens * chars_per_token))

    chunks: list[ChunkDraft] = []
    buffer: list[str] = []
    buffer_chars = 0
    meta_page: int | None = None
    meta_section: str | None = None
    pending_heading: ParsedBlock | None = None

    def emit(text: str, page: int | None, section: str | None) -> None:
        content = text.strip()
        if content:
            chunks.append(
                ChunkDraft(
                    content=content,
                    page_number=page,
                    section_title=section,
                    acl=list(acl),
                )
            )

    def flush(*, keep_overlap: bool) -> None:
        nonlocal buffer, buffer_chars, meta_page, meta_section
        if not buffer:
            return
        content = "\n\n".join(buffer).strip()
        emit(content, meta_page, meta_section)
        if keep_overlap and overlap_chars and content:
            tail = _tail_for_overlap(content, overlap_chars)
            buffer = [tail] if tail else []
            buffer_chars = len(tail)
        else:
            buffer = []
            buffer_chars = 0
        meta_page = None
        meta_section = None

    for block in blocks:
        if block.block_type is BlockType.TABLE:
            # A table is atomic: keep its Markdown row breaks, never split it.
            table_text = block.text.strip()
            if table_text:
                flush(keep_overlap=False)
                emit(table_text, block.page_number, block.section_title)
            continue

        text = " ".join(block.text.split())
        if not text:
            continue

        if block.block_type is BlockType.HEADING:
            flush(keep_overlap=False)
            pending_heading = block
            continue

        if pending_heading is not None:
            if buffer:
                flush(keep_overlap=False)
            buffer = [pending_heading.text]
            buffer_chars = len(pending_heading.text)
            meta_page = pending_heading.page_number
            meta_section = pending_heading.section_title
            pending_heading = None

        if not buffer:
            meta_page = block.page_number
            meta_section = block.section_title

        if buffer_chars + len(text) + 2 > target_chars and buffer:
            flush(keep_overlap=True)
            meta_page = block.page_number
            meta_section = block.section_title

        if len(text) > target_chars * 2:
            flush(keep_overlap=False)
            pieces = _split_long_text(text, target_chars, overlap_chars)
            for piece in pieces[:-1]:
                emit(piece, block.page_number, block.section_title)
            last = pieces[-1]
            buffer = [last]
            buffer_chars = len(last)
            meta_page = block.page_number
            meta_section = block.section_title
            continue

        buffer.append(text)
        buffer_chars += len(text) + 2
        if meta_page is None:
            meta_page = block.page_number
        if meta_section is None:
            meta_section = block.section_title

    flush(keep_overlap=False)
    return chunks
