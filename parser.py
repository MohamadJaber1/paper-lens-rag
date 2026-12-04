"""Convert scientific PDFs into structure-aware retrieval chunks."""
import re
from functools import lru_cache
from pathlib import Path

from config import CHUNK_MAX_TOKENS, EMBED_MODEL
from models import ParsedChunk, ParsedPaper

REFERENCE_HEADINGS = {"references", "bibliography", "works cited", "literature cited"}


@lru_cache(maxsize=1)
def _pipeline():
    """Load the parser and tokenizer once; both are expensive model objects."""
    from docling.chunking import HybridChunker
    from docling.document_converter import DocumentConverter
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
    from transformers import AutoTokenizer

    tokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(EMBED_MODEL),
        max_tokens=CHUNK_MAX_TOKENS,
    )
    return DocumentConverter(), HybridChunker(tokenizer=tokenizer, merge_peers=True)


def _pages(meta) -> list[int]:
    pages: set[int] = set()
    for item in getattr(meta, "doc_items", []) or []:
        for provenance in getattr(item, "prov", []) or []:
            page = getattr(provenance, "page_no", None)
            if isinstance(page, int):
                pages.add(page)
    return sorted(pages)


def _content_type(meta, section: str) -> str:
    if section.strip().casefold() in REFERENCE_HEADINGS:
        return "reference"
    labels = " ".join(
        str(getattr(item, "label", "")).casefold()
        for item in (getattr(meta, "doc_items", []) or [])
    )
    if "table" in labels:
        return "table"
    if "picture" in labels or "figure" in labels:
        return "figure"
    if "formula" in labels or "equation" in labels:
        return "formula"
    return "text"


def _title(chunks: list[ParsedChunk], fallback: str) -> str:
    title = next((chunk.section for chunk in chunks if chunk.section), fallback)
    return title[:300]


def _year_from_text(front_pages: str, full_text: str) -> int | None:
    """Prefer a title-page venue year, then the paper's own modern arXiv ID."""
    venue = re.search(
        r"(?im)^[^\n]*(?:conference|proceedings|journal|symposium)[^\n]*\b((?:19|20)\d{2})\b",
        front_pages,
    )
    if venue:
        return int(venue.group(1))
    arxiv = re.search(
        r"(?i)\barxiv:(\d{2})(?:0[1-9]|1[0-2])\.\d{4,5}(?:v\d+)?\b",
        full_text,
    )
    return 2000 + int(arxiv.group(1)) if arxiv else None


def _publication_year(path: Path) -> int | None:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    pages = [page.get_textpage().get_text_range() for page in pdf]
    return _year_from_text("\n".join(pages[:2]), "\n".join(pages))


def parse_pdf(path: Path) -> ParsedPaper:
    """Parse one PDF while retaining sections, tables, captions, and page provenance."""
    converter, chunker = _pipeline()
    document = converter.convert(path).document
    parsed: list[ParsedChunk] = []

    for chunk in chunker.chunk(document):
        text = chunk.text.strip()
        if not text:
            continue
        headings = getattr(chunk.meta, "headings", []) or []
        section = " > ".join(str(value).strip() for value in headings if str(value).strip())
        pages = _pages(chunk.meta)
        parsed.append(ParsedChunk(
            text=text,
            embedding_text=chunker.contextualize(chunk).strip(),
            section=section,
            content_type=_content_type(chunk.meta, headings[-1] if headings else ""),
            page_start=pages[0] if pages else None,
            page_end=pages[-1] if pages else None,
        ))

    if not parsed:
        raise ValueError("No readable text was found in this PDF.")
    page_numbers = [page for chunk in parsed for page in (chunk.page_start, chunk.page_end) if page]
    return ParsedPaper(
        title=_title(parsed, path.stem.replace("_", " ")),
        year=_publication_year(path),
        pages=max(page_numbers, default=0),
        chunks=parsed,
    )
