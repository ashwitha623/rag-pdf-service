"""Domain exceptions. Each maps to a stable error code and HTTP status in the API layer."""

from __future__ import annotations

from typing import Any


class RAGServiceError(Exception):
    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class InvalidDocumentError(RAGServiceError):
    status_code = 422
    code = "invalid_document"


class UnsupportedFileTypeError(RAGServiceError):
    status_code = 415
    code = "unsupported_file_type"


class FileTooLargeError(RAGServiceError):
    status_code = 413
    code = "file_too_large"


class TooManyFilesError(RAGServiceError):
    status_code = 400
    code = "too_many_files"


class DocumentNotFoundError(RAGServiceError):
    status_code = 404
    code = "document_not_found"


class EmptyIndexError(RAGServiceError):
    status_code = 409
    code = "index_empty"
