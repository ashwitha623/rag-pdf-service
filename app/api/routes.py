"""HTTP endpoints. Thin: validate input, call the service, map results to schemas."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Request, UploadFile, status

from app import __version__
from app.api.schemas import (
    DocumentOut,
    ErrorResponse,
    HealthResponse,
    IngestItemOut,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SourceOut,
)
from app.config import Settings
from app.core.metrics import MetricsRegistry
from app.exceptions import TooManyFilesError
from app.services.rag_service import RAGService

router = APIRouter()
api = APIRouter(prefix="/api/v1")

ERRORS = {code: {"model": ErrorResponse} for code in (400, 404, 409, 413, 415, 422, 500)}


def get_service(request: Request) -> RAGService:
    return request.app.state.service


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_metrics(request: Request) -> MetricsRegistry:
    return request.app.state.metrics


ServiceDep = Annotated[RAGService, Depends(get_service)]
SettingsDep = Annotated[Settings, Depends(get_settings_dep)]


@router.get("/health", response_model=HealthResponse, tags=["ops"])
async def health(service: ServiceDep, settings: SettingsDep) -> HealthResponse:
    stats = service.stats()
    return HealthResponse(
        status="ok",
        version=__version__,
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
        documents=stats["documents"],
        vectors=stats["vectors"],
    )


@api.post(
    "/documents",
    response_model=IngestResponse,
    tags=["documents"],
    responses=ERRORS,
    summary="Upload one or more PDFs to index",
)
async def upload_documents(
    service: ServiceDep,
    settings: SettingsDep,
    files: Annotated[list[UploadFile], File(description="PDF files")],
) -> IngestResponse:
    if len(files) > settings.max_files_per_request:
        raise TooManyFilesError(
            f"At most {settings.max_files_per_request} files per request (got {len(files)})"
        )
    payloads: list[tuple[str, bytes]] = []
    for upload in files:
        # Read at most limit+1 bytes: enough to detect an oversized file without buffering it all.
        data = await upload.read(settings.max_upload_bytes + 1)
        payloads.append((upload.filename or "upload.pdf", data))
        await upload.close()

    results = await service.ingest_many(payloads)
    items = [
        IngestItemOut(
            filename=r.filename,
            status=r.status,
            document=DocumentOut.from_record(r.record) if r.record else None,
            error_code=r.error_code,
            error=r.error,
        )
        for r in results
    ]
    return IngestResponse(
        ingested=sum(i.status == "ingested" for i in items),
        duplicates=sum(i.status == "duplicate" for i in items),
        failed=sum(i.status == "failed" for i in items),
        results=items,
    )


@api.get("/documents", response_model=list[DocumentOut], tags=["documents"])
async def list_documents(service: ServiceDep) -> list[DocumentOut]:
    return [DocumentOut.from_record(r) for r in service.list_documents()]


@api.delete(
    "/documents/{doc_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["documents"],
    responses=ERRORS,
)
async def delete_document(doc_id: str, service: ServiceDep) -> None:
    await service.delete_document(doc_id)


@api.post("/query", response_model=QueryResponse, tags=["query"], responses=ERRORS)
async def query(body: QueryRequest, service: ServiceDep) -> QueryResponse:
    result = await service.query(body.question, body.top_k)
    return QueryResponse(
        answer=result.answer,
        citations=result.citations,
        sources=[SourceOut.from_chunk(i, c) for i, c in enumerate(result.sources, start=1)],
        grounded=result.grounded,
        cached=result.cached,
        degraded=result.degraded,
        timings_ms=result.timings_ms,
    )


@api.get("/metrics", tags=["ops"])
async def metrics(
    service: ServiceDep, registry: Annotated[MetricsRegistry, Depends(get_metrics)]
) -> dict:
    return {"service": service.stats(), **registry.snapshot()}


router.include_router(api)
