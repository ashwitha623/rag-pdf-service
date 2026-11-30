"""Vector store abstraction and a FAISS implementation.

The service depends on ``VectorStoreRepository`` (dependency inversion), so FAISS can be
replaced by Chroma, pgvector or Pinecone without touching business logic.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    content: str
    score: float  # cosine similarity in [-1, 1]; higher is more relevant
    metadata: dict[str, Any] = field(default_factory=dict)


def _unit(vectors: list[list[float]]) -> list[list[float]]:
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (arr / norms).tolist()


class VectorStoreRepository(ABC):
    @abstractmethod
    async def add(self, documents: list[Document], ids: list[str]) -> None: ...

    @abstractmethod
    async def search(self, query: str, k: int) -> list[RetrievedChunk]: ...

    @abstractmethod
    async def delete(self, ids: list[str]) -> None: ...

    @abstractmethod
    async def persist(self) -> None: ...

    @abstractmethod
    def count(self) -> int: ...


class FaissVectorStore(VectorStoreRepository):
    """FAISS inner-product index over unit-length vectors (= cosine similarity).

    Concurrency: embedding (slow, network-bound for OpenAI) happens *outside* the lock so
    concurrent uploads and queries embed in parallel; only the FAISS mutation/search itself,
    which is not thread-safe, is serialised. FAISS calls run in a worker thread so they
    never block the event loop.
    """

    def __init__(self, embeddings: Embeddings, index_dir: Path) -> None:
        self._embeddings = embeddings
        self._index_dir = index_dir
        self._lock = asyncio.Lock()
        self._store: FAISS | None = None
        # We L2-normalise vectors ourselves (see _unit) so inner product == cosine similarity.
        self._kwargs = {"distance_strategy": DistanceStrategy.MAX_INNER_PRODUCT}

    def load(self) -> None:
        if (self._index_dir / "index.faiss").exists():
            self._store = FAISS.load_local(
                str(self._index_dir),
                self._embeddings,
                allow_dangerous_deserialization=True,  # files are written only by this service
                **self._kwargs,
            )
            logger.info("loaded FAISS index", extra={"vectors": self.count()})

    async def add(self, documents: list[Document], ids: list[str]) -> None:
        if not documents:
            return
        texts = [d.page_content for d in documents]
        vectors = _unit(await self._embeddings.aembed_documents(texts))
        pairs = list(zip(texts, vectors, strict=True))
        metadatas = [d.metadata for d in documents]
        async with self._lock:
            if self._store is None:
                self._store = await asyncio.to_thread(
                    FAISS.from_embeddings,
                    pairs,
                    self._embeddings,
                    metadatas=metadatas,
                    ids=ids,
                    **self._kwargs,
                )
            else:
                await asyncio.to_thread(self._store.add_embeddings, pairs, metadatas, ids)

    async def search(self, query: str, k: int) -> list[RetrievedChunk]:
        if self._store is None or self.count() == 0:
            return []
        vector = _unit([await self._embeddings.aembed_query(query)])[0]
        async with self._lock:
            store = self._store
            hits = await asyncio.to_thread(
                store.similarity_search_with_score_by_vector, vector, min(k, self.count())
            )
        return [
            RetrievedChunk(content=doc.page_content, score=float(score), metadata=doc.metadata)
            for doc, score in hits
        ]

    async def delete(self, ids: list[str]) -> None:
        if self._store is None or not ids:
            return
        async with self._lock:
            await asyncio.to_thread(self._store.delete, ids)

    async def persist(self) -> None:
        """Write to a temp dir, then swap files in, so a crash never leaves a torn index."""
        if self._store is None:
            return
        async with self._lock:
            await asyncio.to_thread(self._persist_sync)

    def _persist_sync(self) -> None:
        tmp_dir = self._index_dir.with_name(self._index_dir.name + ".tmp")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        assert self._store is not None
        self._store.save_local(str(tmp_dir))
        self._index_dir.mkdir(parents=True, exist_ok=True)
        for item in tmp_dir.iterdir():
            os.replace(item, self._index_dir / item.name)
        shutil.rmtree(tmp_dir, ignore_errors=True)

    def count(self) -> int:
        return int(self._store.index.ntotal) if self._store is not None else 0
