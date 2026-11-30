"""Embedding providers.

* ``openai``  - OpenAIEmbeddings (production quality, costs money).
* ``hashing`` - deterministic feature-hashing embeddings: no network, no key, no cost.
  Captures lexical overlap only, which is enough for local development, CI and demos.
"""

from __future__ import annotations

import hashlib
from itertools import pairwise

import numpy as np
from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.core.text import tokenize


class HashingEmbeddings(Embeddings):
    """Signed feature hashing over unigrams + bigrams, L2-normalised.

    Cosine similarity of two vectors approximates their (weighted) token overlap.
    Deterministic across processes (blake2b, not Python's salted ``hash``), so a persisted
    index stays valid after a restart.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        tokens = tokenize(text)
        bigrams = [f"{a}_{b}" for a, b in pairwise(tokens)]
        return tokens + bigrams

    def _embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        for feature in self._features(text):
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def build_embeddings(settings: Settings) -> Embeddings:
    if settings.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            api_key=settings.openai_api_key,
            chunk_size=256,  # texts per API request: fewer round-trips when ingesting
            max_retries=settings.llm_max_retries,
        )
    return HashingEmbeddings(dim=settings.hashing_embedding_dim)
