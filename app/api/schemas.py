"""Request/response models: the public API contract."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.core.vectorstore import RetrievedChunk
from app.services.registry import DocumentRecord


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000, examples=["What is the refund policy?"])
    top_k: int | None = Field(default=None, ge=1, le=20, description="Chunks to retrieve")

    @field_validator("question")
    @classmethod
    def _strip(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 3:
            raise ValueError("question must contain at least 3 non-space characters")
        return value


class SourceOut(BaseModel):
    number: int = Field(description="The [n] used in the answer's citations")
    doc_id: str
    filename: str
    page: int
    score: float
    snippet: str

    @classmethod
    def from_chunk(cls, number: int, chunk: RetrievedChunk, snippet_len: int = 300) -> SourceOut:
        text = chunk.content
        return cls(
            number=number,
            doc_id=chunk.metadata.get("doc_id", ""),
            filename=chunk.metadata.get("filename", ""),
            page=int(chunk.metadata.get("page", 0)),
            score=round(chunk.score, 4),
            snippet=text if len(text) <= snippet_len else text[:snippet_len].rstrip() + "...",
        )


class QueryResponse(BaseModel):
    answer: str
    citations: list[int]
    sources: list[SourceOut]
    grounded: bool = Field(description="True when the answer cites at least one source")
    cached: bool
    degraded: bool = Field(description="True when the LLM failed and only sources are returned")
    timings_ms: dict[str, float]


class DocumentOut(BaseModel):
    doc_id: str
    filename: str
    pages: int
    chunks: int
    size_bytes: int
    sha256: str
    created_at: str

    @classmethod
    def from_record(cls, record: DocumentRecord) -> DocumentOut:
        return cls(
            doc_id=record.doc_id,
            filename=record.filename,
            pages=record.pages,
            chunks=record.chunks,
            size_bytes=record.size_bytes,
            sha256=record.sha256,
            created_at=record.created_at,
        )


class IngestItemOut(BaseModel):
    filename: str
    status: Literal["ingested", "duplicate", "failed"]
    document: DocumentOut | None = None
    error_code: str | None = None
    error: str | None = None


class IngestResponse(BaseModel):
    ingested: int
    duplicates: int
    failed: int
    results: list[IngestItemOut]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    llm_provider: str
    embedding_provider: str
    documents: int
    vectors: int


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    error: ErrorBody
