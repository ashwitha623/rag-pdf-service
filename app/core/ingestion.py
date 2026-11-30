"""PDF validation, text extraction and chunking."""

from __future__ import annotations

import hashlib
import io
import logging
from pathlib import PurePath

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.core.text import normalize_whitespace
from app.exceptions import FileTooLargeError, InvalidDocumentError, UnsupportedFileTypeError

logger = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF-"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_pdf_upload(filename: str, data: bytes, max_bytes: int) -> None:
    """Cheap checks before any parsing: extension, magic bytes, size."""
    if PurePath(filename).suffix.lower() != ".pdf":
        raise UnsupportedFileTypeError(f"'{filename}' is not a .pdf file")
    if len(data) > max_bytes:
        raise FileTooLargeError(
            f"'{filename}' exceeds the {max_bytes // (1024 * 1024)} MB upload limit"
        )
    if not data.startswith(PDF_MAGIC):
        raise UnsupportedFileTypeError(f"'{filename}' does not look like a PDF (bad header)")


class PdfIngestor:
    """Turns raw PDF bytes into page-aware, overlapping chunks ready for embedding."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150) -> None:
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def extract_pages(self, data: bytes) -> list[str]:
        """Return the text of each page (1 entry per page, possibly empty). CPU-bound."""
        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted and not reader.decrypt(""):
                raise InvalidDocumentError("PDF is password-protected")
            return [page.extract_text() or "" for page in reader.pages]
        except InvalidDocumentError:
            raise
        except (PdfReadError, ValueError, KeyError, TypeError) as exc:
            raise InvalidDocumentError(f"Could not parse PDF: {exc}") from exc

    def chunk(self, pages: list[str], *, doc_id: str, filename: str) -> list[Document]:
        """Split per page so every chunk keeps an accurate page number for citations."""
        chunks: list[Document] = []
        for page_no, raw in enumerate(pages, start=1):
            text = normalize_whitespace(raw)
            if not text:
                continue
            for piece in self._splitter.split_text(text):
                chunks.append(
                    Document(
                        page_content=piece,
                        metadata={
                            "doc_id": doc_id,
                            "filename": filename,
                            "page": page_no,
                            "chunk_index": len(chunks),
                        },
                    )
                )
        if not chunks:
            raise InvalidDocumentError(
                "No extractable text found (scanned/image-only PDFs need OCR, which is not enabled)"
            )
        logger.info(
            "chunked document",
            extra={"doc_id": doc_id, "pages": len(pages), "chunks": len(chunks)},
        )
        return chunks
