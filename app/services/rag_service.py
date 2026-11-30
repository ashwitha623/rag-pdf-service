"""Business logic: ingest PDFs and answer questions over them.

Production concerns handled here:
* Cost   - answer cache, duplicate-upload detection (no re-embedding), and no LLM call
           when retrieval finds nothing relevant.
* Safety - LLM timeout + retry with backoff; on failure, degrade gracefully to returning
           the retrieved passages instead of an error.
* Concurrency - files in one upload are parsed and embedded concurrently (bounded by a
           semaphore); index/registry writes are serialised by a commit lock.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from langchain_core.runnables import Runnable

from app.config import Settings
from app.core.cache import AsyncTTLCache, make_cache_key
from app.core.ingestion import PdfIngestor, sha256_bytes, validate_pdf_upload
from app.core.metrics import MetricsRegistry
from app.core.rag_chain import NO_ANSWER, format_context, validate_answer
from app.core.resilience import retry_async, timed
from app.core.text import normalize_question
from app.core.vectorstore import RetrievedChunk, VectorStoreRepository
from app.exceptions import DocumentNotFoundError, EmptyIndexError, RAGServiceError
from app.services.registry import DocumentRecord, DocumentRegistry

logger = logging.getLogger(__name__)

DEGRADED_ANSWER = (
    "The answer generator is temporarily unavailable. "
    "The most relevant passages from your documents are listed in the sources."
)


@dataclass(frozen=True)
class IngestResult:
    filename: str
    status: Literal["ingested", "duplicate", "failed"]
    record: DocumentRecord | None = None
    error_code: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class QueryResult:
    answer: str
    sources: list[RetrievedChunk]
    citations: list[int]
    grounded: bool
    degraded: bool = False
    cached: bool = False
    timings_ms: dict[str, float] = field(default_factory=dict)


class RAGService:
    def __init__(
        self,
        settings: Settings,
        *,
        store: VectorStoreRepository,
        ingestor: PdfIngestor,
        chain: Runnable,
        registry: DocumentRegistry,
        cache: AsyncTTLCache[QueryResult],
        metrics: MetricsRegistry,
    ) -> None:
        self._settings = settings
        self._store = store
        self._ingestor = ingestor
        self._chain = chain
        self._registry = registry
        self._cache = cache
        self._metrics = metrics
        self._commit_lock = asyncio.Lock()
        self._inflight_hashes: set[str] = set()
        # Bumped on every index change; part of the cache key so stale answers are never served.
        self._index_version = 0
        self._generate = retry_async(attempts=settings.llm_max_retries + 1)(self._generate_once)

    # ------------------------------------------------------------------ ingestion

    async def ingest_many(self, files: list[tuple[str, bytes]]) -> list[IngestResult]:
        semaphore = asyncio.Semaphore(self._settings.ingest_concurrency)

        async def bounded(name: str, data: bytes) -> IngestResult:
            async with semaphore:
                return await self.ingest(name, data)

        return list(await asyncio.gather(*(bounded(n, d) for n, d in files)))

    async def ingest(self, filename: str, data: bytes) -> IngestResult:
        """Never raises for bad input: per-file failures are reported in the result."""
        try:
            return await self._ingest(filename, data)
        except RAGServiceError as exc:
            self._metrics.increment("documents_failed_total")
            logger.warning("ingestion rejected", extra={"upload": filename, "reason": exc.code})
            return IngestResult(filename, "failed", error_code=exc.code, error=exc.message)
        except Exception:
            # e.g. embedding provider outage: fail this file, keep the rest of the batch going.
            self._metrics.increment("documents_failed_total")
            logger.exception("ingestion failed", extra={"upload": filename})
            return IngestResult(
                filename,
                "failed",
                error_code="ingestion_error",
                error="Unexpected error while indexing this file. Please retry.",
            )

    async def _ingest(self, filename: str, data: bytes) -> IngestResult:
        validate_pdf_upload(filename, data, self._settings.max_upload_bytes)
        digest = sha256_bytes(data)

        # Check-and-claim with no await in between: atomic on the event loop, so two
        # identical uploads racing each other can't both be embedded.
        existing = self._registry.get_by_hash(digest)
        if existing is not None or digest in self._inflight_hashes:
            self._metrics.increment("documents_duplicate_total")
            return IngestResult(filename, "duplicate", record=existing)
        self._inflight_hashes.add(digest)

        try:
            start = time.perf_counter()
            pages = await asyncio.to_thread(self._ingestor.extract_pages, data)
            doc_id = uuid.uuid4().hex[:12]
            chunks = self._ingestor.chunk(pages, doc_id=doc_id, filename=filename)
            chunk_ids = [f"{doc_id}:{i}" for i in range(len(chunks))]
            await self._store.add(chunks, chunk_ids)

            record = DocumentRecord(
                doc_id=doc_id,
                filename=filename,
                sha256=digest,
                pages=len(pages),
                chunk_ids=chunk_ids,
                size_bytes=len(data),
            )
            async with self._commit_lock:
                self._registry.add(record)
                await self._store.persist()
                await asyncio.to_thread(self._registry.save)
                await self._invalidate_answers()
        finally:
            self._inflight_hashes.discard(digest)

        elapsed = (time.perf_counter() - start) * 1000
        self._metrics.increment("documents_ingested_total")
        self._metrics.increment("chunks_indexed_total", len(chunk_ids))
        self._metrics.observe_ms("ingest_latency_ms", elapsed)
        logger.info(
            "document ingested",
            extra={"doc_id": doc_id, "chunks": len(chunk_ids), "ms": round(elapsed, 1)},
        )
        return IngestResult(filename, "ingested", record=record)

    async def delete_document(self, doc_id: str) -> DocumentRecord:
        async with self._commit_lock:
            record = self._registry.get(doc_id)
            if record is None:
                raise DocumentNotFoundError(f"Document '{doc_id}' not found")
            await self._store.delete(record.chunk_ids)
            self._registry.remove(doc_id)
            await self._store.persist()
            await asyncio.to_thread(self._registry.save)
            await self._invalidate_answers()
        logger.info("document deleted", extra={"doc_id": doc_id})
        return record

    def list_documents(self) -> list[DocumentRecord]:
        return self._registry.list()

    async def _invalidate_answers(self) -> None:
        self._index_version += 1
        await self._cache.clear()

    # ------------------------------------------------------------------ querying

    async def query(self, question: str, top_k: int | None = None) -> QueryResult:
        k = top_k or self._settings.default_top_k
        self._metrics.increment("queries_total")
        key = make_cache_key(normalize_question(question), k, self._index_version)

        if (hit := await self._cache.get(key)) is not None:
            self._metrics.increment("cache_hits_total")
            return replace(hit, cached=True)

        if self._store.count() == 0:
            raise EmptyIndexError("No documents have been ingested yet. Upload a PDF first.")

        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        hits = await self._store.search(question, k)
        sources = [h for h in hits if h.score >= self._settings.min_relevance_score]
        timings["retrieval_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        self._metrics.observe_ms("retrieval_latency_ms", timings["retrieval_ms"])

        if not sources:
            # Nothing relevant: skip the LLM entirely (saves cost and avoids hallucination).
            self._metrics.increment("queries_no_context_total")
            result = QueryResult(NO_ANSWER, [], [], grounded=False, timings_ms=timings)
            await self._cache.set(key, result)
            return result

        t1 = time.perf_counter()
        try:
            raw = await self._generate({"context": format_context(sources), "question": question})
        except Exception:
            self._metrics.increment("llm_failures_total")
            logger.exception("LLM generation failed; returning degraded response")
            timings["generation_ms"] = round((time.perf_counter() - t1) * 1000, 2)
            # Degraded results are deliberately NOT cached: the next request should retry.
            return QueryResult(
                DEGRADED_ANSWER, sources, [], grounded=False, degraded=True, timings_ms=timings
            )
        timings["generation_ms"] = round((time.perf_counter() - t1) * 1000, 2)

        answer = validate_answer(raw, len(sources))
        result = QueryResult(
            answer=answer.text,
            sources=sources,
            citations=answer.citations,
            grounded=answer.grounded,
            timings_ms=timings,
        )
        await self._cache.set(key, result)
        return result

    async def _generate_once(self, inputs: dict[str, Any]) -> str:
        self._metrics.increment("llm_calls_total")
        call = timed(self._metrics, "llm_latency_ms")(self._chain.ainvoke)
        return await asyncio.wait_for(call(inputs), timeout=self._settings.llm_timeout_seconds)

    # ------------------------------------------------------------------ observability

    def stats(self) -> dict[str, Any]:
        return {
            "documents": len(self._registry),
            "vectors": self._store.count(),
            "index_version": self._index_version,
            "cache": self._cache.snapshot(),
        }
