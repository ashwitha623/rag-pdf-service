"""Composition root: the only place that knows which concrete classes are used."""

from __future__ import annotations

from app.config import Settings
from app.core.cache import AsyncTTLCache
from app.core.embeddings import build_embeddings
from app.core.ingestion import PdfIngestor
from app.core.llm import build_llm
from app.core.metrics import MetricsRegistry
from app.core.rag_chain import build_answer_chain
from app.core.vectorstore import FaissVectorStore
from app.services.rag_service import RAGService
from app.services.registry import DocumentRegistry


def build_service(settings: Settings, metrics: MetricsRegistry) -> RAGService:
    settings.data_dir.mkdir(parents=True, exist_ok=True)

    store = FaissVectorStore(build_embeddings(settings), settings.index_dir)
    store.load()
    registry = DocumentRegistry(settings.registry_path)
    registry.load()

    return RAGService(
        settings,
        store=store,
        ingestor=PdfIngestor(settings.chunk_size, settings.chunk_overlap),
        chain=build_answer_chain(build_llm(settings)),
        registry=registry,
        cache=AsyncTTLCache(settings.cache_max_entries, settings.cache_ttl_seconds),
        metrics=metrics,
    )
