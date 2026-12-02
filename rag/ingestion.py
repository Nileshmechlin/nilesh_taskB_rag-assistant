"""Document loading, cleaning and chunking.

Supported: PDF (per-page text via pypdf), TXT and Markdown.
Every chunk keeps source name, page number and a stable chunk identifier.
"""
from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from .config import settings
from .guardrails import scan_for_injection
from .models import Chunk

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}


class IngestionError(Exception):
    """Raised for files that cannot be ingested (empty, corrupt, unsupported)."""


@dataclass
class Page:
    number: int
    text: str


# --------------------------------------------------------------------------- loading
def load_pages(filename: str, data: bytes) -> list[Page]:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise IngestionError(f"Unsupported file type '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}")
    if not data or not data.strip():
        raise IngestionError("File is empty.")
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise IngestionError(f"File exceeds {settings.max_upload_mb} MB limit.")

    if ext == ".pdf":
        return _load_pdf(data)
    return _load_text(data)


def _load_pdf(data: bytes) -> list[Page]:
    if not data.lstrip().startswith(b"%PDF"):
        raise IngestionError("File has a .pdf extension but is not a valid PDF (missing %PDF header).")
    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:  # noqa: BLE001
                raise IngestionError("PDF is encrypted and cannot be read.") from exc
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            try:
                txt = page.extract_text() or ""
            except Exception:  # noqa: BLE001 - one bad page must not kill the document
                txt = ""
            pages.append(Page(i, txt))
    except IngestionError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError, OSError) as exc:
        raise IngestionError(f"Corrupt or unreadable PDF: {exc}") from exc
    if not any(p.text.strip() for p in pages):
        raise IngestionError("PDF contains no extractable text (scanned image PDF?).")
    return pages


def _load_text(data: bytes) -> list[Page]:
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:  # pragma: no cover - latin-1 never fails
        raise IngestionError("Could not decode text file.")
    if "\x00" in text[:2000]:
        raise IngestionError("File looks binary, not text.")
    if not text.strip():
        raise IngestionError("File is empty.")
    return [Page(1, text)]


# --------------------------------------------------------------------------- cleaning
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_MULTI_SPACE = re.compile(r"[ \t]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_ARXIV_STAMP = re.compile(r"arXiv:\d{4}\.\d{4,5}v\d+\s+\[[^\]]+\]\s+\d+\s+\w+\s+\d{4}")
_PAGE_NUMBER_LINE = re.compile(r"^\s*\d{1,3}\s*$", re.MULTILINE)


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(ch for ch in text if ch == "\n" or ch == "\t" or unicodedata.category(ch)[0] != "C")
    text = _ARXIV_STAMP.sub(" ", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)          # re-join words hyphenated across lines
    text = _PAGE_NUMBER_LINE.sub("", text)            # lone page numbers
    text = _MULTI_SPACE.sub(" ", text)
    text = _MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


# --------------------------------------------------------------------------- chunking
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(\[])")
_TOKEN = re.compile(r"\S+")


def count_tokens(text: str) -> int:
    """Whitespace token count. ~1.3 model tokens per word for English; cheap and dependency-free."""
    return len(_TOKEN.findall(text))


def _split_units(text: str) -> list[str]:
    """Paragraphs first, then sentences, then hard word windows for run-on text."""
    units: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.replace("\n", " ").strip()
        if not para:
            continue
        if count_tokens(para) <= settings.chunk_size_tokens:
            units.append(para)
            continue
        for sent in _SENTENCE_SPLIT.split(para):
            sent = sent.strip()
            if not sent:
                continue
            words = sent.split()
            if len(words) <= settings.chunk_size_tokens:
                units.append(sent)
            else:  # pathological sentence (tables, equations) -> hard split
                step = settings.chunk_size_tokens
                units.extend(" ".join(words[i:i + step]) for i in range(0, len(words), step))
    return units


def chunk_page(text: str) -> list[str]:
    """Greedy packing of paragraph/sentence units up to chunk_size with token overlap.

    Overlap is taken from the *tail sentences* of the previous chunk so a chunk never starts
    mid-sentence.
    """
    size, overlap = settings.chunk_size_tokens, settings.chunk_overlap_tokens
    units = _split_units(text)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for unit in units:
        ulen = count_tokens(unit)
        if current and current_len + ulen > size:
            chunks.append(" ".join(current))
            # carry over trailing units up to `overlap` tokens
            carry: list[str] = []
            carry_len = 0
            for prev in reversed(current):
                plen = count_tokens(prev)
                if carry_len + plen > overlap:
                    break
                carry.insert(0, prev)
                carry_len += plen
            current, current_len = carry, carry_len
        current.append(unit)
        current_len += ulen
    if current:
        chunks.append(" ".join(current))
    return chunks


def _slug(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", name)


def chunk_document(filename: str, pages: list[Page]) -> list[Chunk]:
    source = _slug(Path(filename).name)
    out: list[Chunk] = []
    idx = 0
    pending_tail = ""  # very small page fragments get merged into the next page's first chunk
    for page in pages:
        cleaned = clean_text(page.text)
        if not cleaned:
            continue
        if pending_tail:
            cleaned = pending_tail + "\n\n" + cleaned
            pending_tail = ""
        for piece in chunk_page(cleaned):
            n = count_tokens(piece)
            if n < settings.min_chunk_tokens:
                if out and out[-1].source == source:
                    pending_tail = piece  # merge forward rather than emit a useless micro-chunk
                    continue
            flagged, matches = scan_for_injection(piece)
            out.append(Chunk(
                chunk_id=f"{source}::p{page.number}::c{idx}",
                source=source,
                page=page.number,
                chunk_index=idx,
                text=piece,
                n_tokens=n,
                injection_flag=flagged,
                injection_matches=matches,
            ))
            idx += 1
    if pending_tail and out:
        last = out[-1]
        last.text += " " + pending_tail
        last.n_tokens = count_tokens(last.text)
    if not out:
        raise IngestionError("No usable text after cleaning.")
    return out
