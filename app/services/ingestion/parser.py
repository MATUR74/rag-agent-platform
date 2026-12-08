"""Document parsing into structured blocks.

Supported formats: PDF (PyMuPDF), DOCX (python-docx), TXT. Tables are converted
to Markdown and never merged into paragraphs. Scanned PDFs can fall back to OCR
if ``OCR_ENABLED=true``; otherwise a domain error is raised instead of silently
indexing an empty document.
"""

from __future__ import annotations

import io
import statistics
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

from app.core.config import Settings
from app.schemas.contracts import BlockType, ParsedBlock

SUPPORTED_SUFFIXES = {".pdf", ".docx", ".txt"}

_HEADING_MAX_CHARS = 120
_MIN_TEXT_CHARS_PER_PAGE = 40
# Hard structural bounds checked before any archive is expanded in memory.
_MAX_DOCX_ENTRIES = 5000
_MAX_DOCX_ENTRY_BYTES = 64 * 1024 * 1024


class ParserError(Exception):
    """The document cannot be parsed into text."""


class OcrRequiredError(ParserError):
    """The PDF looks scanned and OCR is disabled."""


def parse_document(data: bytes, *, filename: str, settings: Settings) -> list[ParsedBlock]:
    """Parse raw bytes into ordered blocks with page/section metadata."""
    if not data:
        raise ParserError("Document is empty")
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ParserError(f"Unsupported document type: {suffix or 'unknown'}")
    try:
        if suffix == ".pdf":
            return _parse_pdf(data, settings)
        if suffix == ".docx":
            return _parse_docx(data, settings)
        return _parse_txt(data, settings)
    except ParserError:
        raise
    except Exception as exc:  # noqa: BLE001 - library errors are not API-safe
        raise ParserError(f"Cannot parse {suffix} document") from exc


def _rows_to_markdown(rows: Iterable[Iterable[object]]) -> str:
    """Render a table as GitHub-flavoured Markdown without dropping cells."""
    cleaned: list[list[str]] = []
    for row in rows:
        cells = [
            " ".join(str(cell).replace("\n", " ").split()) if cell is not None else ""
            for cell in row
        ]
        if cells:
            cleaned.append(cells)
    if not cleaned:
        return ""
    width = max(len(row) for row in cleaned)
    padded = [row + [""] * (width - len(row)) for row in cleaned]
    header = "| " + " | ".join(padded[0]) + " |"
    separator = "| " + " | ".join(["---"] * width) + " |"
    body = ["| " + " | ".join(row) + " |" for row in padded[1:]]
    return "\n".join([header, separator, *body])


def _block_text(block: dict) -> tuple[str, float]:
    spans = [span for line in block.get("lines", []) for span in line.get("spans", [])]
    if not spans:
        return "", 0.0
    lines: list[str] = []
    for line in block.get("lines", []):
        line_text = "".join(span.get("text", "") for span in line.get("spans", []))
        if line_text.strip():
            lines.append(line_text.strip())
    text = " ".join(" ".join(lines).split())
    sizes = [float(span.get("size", 0.0)) for span in spans if span.get("size")]
    return text, max(sizes) if sizes else 0.0


def _ocr_page(page: object) -> str:
    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise ParserError("OCR is enabled but pytesseract/Pillow are not installed") from exc
    pixmap = page.get_pixmap(dpi=200)  # type: ignore[attr-defined]
    image = Image.open(io.BytesIO(pixmap.tobytes("png")))
    try:
        return str(pytesseract.image_to_string(image, lang="rus+eng")).strip()
    except Exception as exc:  # noqa: BLE001 - tesseract binary errors
        raise ParserError("OCR failed: tesseract is not available") from exc


def _parse_pdf(data: bytes, settings: Settings) -> list[ParsedBlock]:
    import pymupdf as fitz

    document = fitz.open(stream=data, filetype="pdf")
    if document.page_count == 0:
        raise ParserError("PDF has no pages")
    if document.page_count > settings.max_pdf_pages:
        raise ParserError(f"PDF has {document.page_count} pages, limit is {settings.max_pdf_pages}")
    blocks: list[ParsedBlock] = []
    current_section: str | None = None
    total_text_chars = 0
    pages = cast(Any, document)

    for page_index, page in enumerate(pages, start=1):
        page_blocks: list[ParsedBlock] = []
        table_rects = []
        try:
            tables = page.find_tables().tables
        except Exception:  # noqa: BLE001 - table detection is best-effort
            tables = []
        for table in tables:
            try:
                markdown = _rows_to_markdown(table.extract())
            except Exception:  # noqa: BLE001 - malformed table
                continue
            if markdown:
                page_blocks.append(
                    ParsedBlock(
                        text=markdown,
                        page_number=page_index,
                        section_title=current_section,
                        block_type=BlockType.TABLE,
                    )
                )
                table_rects.append(fitz.Rect(table.bbox))

        raw_blocks = page.get_text("dict").get("blocks", [])
        sizes: list[float] = []
        for raw in raw_blocks:
            if raw.get("type") != 0:
                continue
            text, max_size = _block_text(raw)
            if text and max_size:
                sizes.append(max_size)
        median_size = statistics.median(sizes) if sizes else 0.0

        for raw in raw_blocks:
            if raw.get("type") != 0:
                continue
            rect = fitz.Rect(raw.get("bbox", (0, 0, 0, 0)))
            if any(rect.intersects(table_rect) for table_rect in table_rects):
                continue
            text, max_size = _block_text(raw)
            if not text:
                continue
            total_text_chars += len(text)
            if total_text_chars > settings.max_extracted_chars:
                raise ParserError("PDF text exceeds the extraction limit")
            is_heading = (
                len(text) <= _HEADING_MAX_CHARS
                and median_size > 0
                and max_size >= median_size * 1.15
                and not text.endswith(".")
            )
            if is_heading:
                current_section = text
                page_blocks.append(
                    ParsedBlock(
                        text=text,
                        page_number=page_index,
                        section_title=text,
                        block_type=BlockType.HEADING,
                    )
                )
            else:
                page_blocks.append(
                    ParsedBlock(
                        text=text,
                        page_number=page_index,
                        section_title=current_section,
                        block_type=BlockType.PARAGRAPH,
                    )
                )
        blocks.extend(page_blocks)

    if total_text_chars < _MIN_TEXT_CHARS_PER_PAGE * document.page_count:
        if not settings.ocr_enabled:
            raise OcrRequiredError("PDF appears to be scanned and OCR_ENABLED is false")
        blocks = []
        current_section = None
        for page_index, page in enumerate(pages, start=1):
            text = _ocr_page(page)
            if text:
                total_text_chars += len(text)
                if total_text_chars > settings.max_extracted_chars:
                    raise ParserError("OCR text exceeds the extraction limit")
                blocks.append(
                    ParsedBlock(
                        text=text,
                        page_number=page_index,
                        section_title=current_section,
                        block_type=BlockType.PARAGRAPH,
                    )
                )
    if not blocks:
        raise ParserError("Document has no extractable text")
    return blocks


def _guard_docx_archive(data: bytes, settings: Settings) -> None:
    """Reject zip bombs before ``python-docx`` expands the archive.

    ``ZipInfo.file_size`` is the *declared* uncompressed size, so a bomb is
    rejected without ever allocating the expanded bytes.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
    except zipfile.BadZipFile as exc:
        raise ParserError("DOCX archive is corrupted") from exc
    if len(entries) > _MAX_DOCX_ENTRIES:
        raise ParserError("DOCX archive has too many entries")
    if any(info.file_size > _MAX_DOCX_ENTRY_BYTES for info in entries):
        raise ParserError("DOCX entry is too large")
    if sum(info.file_size for info in entries) > settings.max_docx_uncompressed_bytes:
        raise ParserError("DOCX archive expands beyond the allowed size")


def _parse_docx(data: bytes, settings: Settings) -> list[ParsedBlock]:
    _guard_docx_archive(data, settings)
    from docx import Document as DocxDocument
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = DocxDocument(io.BytesIO(data))
    blocks: list[ParsedBlock] = []
    current_section: str | None = None
    for child in document.element.body.iterchildren():
        tag = str(child.tag)
        if tag.endswith("}p"):
            paragraph = Paragraph(child, document)
            text = paragraph.text.strip()
            if not text:
                continue
            style = (paragraph.style.name if paragraph.style is not None else "") or ""
            style_lower = style.lower()
            if style_lower.startswith("heading") or style_lower == "title":
                current_section = text
                blocks.append(
                    ParsedBlock(
                        text=text,
                        section_title=text,
                        block_type=BlockType.HEADING,
                    )
                )
            else:
                blocks.append(ParsedBlock(text=text, section_title=current_section))
        elif tag.endswith("}tbl"):
            table = Table(child, document)
            rows = [[cell.text for cell in row.cells] for row in table.rows]
            markdown = _rows_to_markdown(rows)
            if markdown:
                blocks.append(
                    ParsedBlock(
                        text=markdown,
                        section_title=current_section,
                        block_type=BlockType.TABLE,
                    )
                )
    if not blocks:
        raise ParserError("DOCX has no text")
    return blocks


def _parse_txt(data: bytes, settings: Settings) -> list[ParsedBlock]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("cp1251", errors="replace")
    if len(text) > settings.max_extracted_chars:
        raise ParserError("TXT text exceeds the extraction limit")
    blocks: list[ParsedBlock] = []
    current_section: str | None = None
    for raw_paragraph in text.replace("\r\n", "\n").split("\n\n"):
        paragraph = " ".join(raw_paragraph.split())
        if not paragraph:
            continue
        if paragraph.startswith("#"):
            heading = paragraph.lstrip("#").strip()
            if heading:
                current_section = heading
                blocks.append(
                    ParsedBlock(
                        text=heading,
                        section_title=heading,
                        block_type=BlockType.HEADING,
                    )
                )
                continue
        blocks.append(ParsedBlock(text=paragraph, section_title=current_section))
    if not blocks:
        raise ParserError("TXT has no text")
    return blocks
