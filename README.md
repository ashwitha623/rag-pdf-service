# RAG PDF Service

[![CI](https://github.com/yugundhar-gurjalwar/rag-pdf-service/actions/workflows/ci.yml/badge.svg)](https://github.com/yugundhar-gurjalwar/rag-pdf-service/actions/workflows/ci.yml)

An async **FastAPI** service for Retrieval-Augmented Generation over PDFs. Upload documents, ask
questions, and get concise answers with **page-level citations**. It is built with LangChain
(LCEL), a persistent **FAISS** vector index, answer caching, retries with backoff, timeouts,
graceful degradation, structured logging and a 47-test pytest suite (97% coverage).

It runs **fully offline by default**, with no API key needed and nothing to pay. Switch one
environment variable to use OpenAI models.

---

## Features

| Area | What it does |
| --- | --- |
| Ingestion | Multi-file PDF upload, validation (extension, magic bytes, size), page-aware chunking, concurrent processing bounded by a semaphore |
| Retrieval | FAISS inner-product index over unit vectors (cosine similarity), relevance threshold, persisted to disk with atomic writes |
| Generation | LCEL chain `prompt \| llm \| parser` with a grounding prompt. The output is validated: citations to sources the model never saw are stripped, and uncited answers are flagged `grounded: false` |
| Cost control | Answer cache (TTL + LRU) keyed by normalised question; duplicate uploads detected by SHA-256 and never re-embedded; **no LLM call** when retrieval finds nothing relevant |
| Resilience | LLM timeout, retry with exponential backoff + jitter, and a degraded mode that returns the retrieved passages instead of a 500 when the LLM is down |
| Observability | JSON or key=value logs with a per-request `X-Request-ID`, a `/metrics` endpoint (counters, p50/p95 latency, cache hit rate) |
| Quality | 47 tests (unit + API integration), Ruff lint/format, GitHub Actions CI on Python 3.11 and 3.12, Docker build |

## Architecture

```mermaid
flowchart LR
    C[Client] -->|POST /documents| API[FastAPI routes]
    C -->|POST /query| API
    API --> S[RAGService]
    S -->|validate, extract, chunk| I[PdfIngestor]
    S -->|embed + add / search| V[(VectorStoreRepository<br/>FAISS)]
    S -->|get / set| K[(AsyncTTLCache)]
    S -->|retry + timeout| L[LCEL chain<br/>prompt, LLM, parser]
    S --> R[(DocumentRegistry<br/>JSON)]
    API -.-> M[Metrics + request-id logging]
```

**Query flow:** normalise the question, then check the cache (a hit returns immediately). On a
miss, embed the question, search FAISS and drop chunks below the relevance threshold. If
nothing is left, answer "I don't know" without calling the LLM. Otherwise run the LCEL chain
with a timeout and retries, validate the citations, cache the result and return it. If the
LLM fails, return the sources with `degraded: true`; degraded results are **not** cached.

**Design choices worth knowing:**

- **Dependency inversion.** `RAGService` depends on the abstract `VectorStoreRepository`, not on
  FAISS. Swapping in Chroma or pgvector means writing one class; the business logic doesn't
  change. All wiring lives in `services/factory.py`.
- **Concurrency without blocking.** PDF parsing and FAISS calls run in worker threads
  (`asyncio.to_thread`). Embedding happens *outside* the index lock, so concurrent uploads and
  queries embed in parallel; only the FAISS mutation or search itself (not thread-safe) is
  serialised.
- **Race-free deduplication.** An upload's hash is checked and claimed with no `await` in
  between, which makes that step atomic on the event loop. Two identical files arriving at
  once can't both be embedded.
- **Cache correctness.** The cache key includes an index version that is bumped on every
  upload or delete, so stale answers are never served.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env            # defaults run fully offline
uvicorn app.main:app --reload   # interactive docs at http://localhost:8000/docs
```

Or with Docker:

```bash
docker compose up --build
```

### Use OpenAI models

```bash
export RAG_LLM_PROVIDER=openai RAG_EMBEDDING_PROVIDER=openai OPENAI_API_KEY=sk-...
```

> Changing the embedding provider changes the vector space. Delete `data/` and re-upload your
> documents afterwards.

The offline providers are a deterministic hashing embedder and an **extractive** model that
returns the best-matching sentences with citations. They exist so the full pipeline can run in
development and CI at zero cost. They match words, not meaning, so use OpenAI for real
semantic answers.

## API

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/v1/documents` | Upload 1..N PDFs (`multipart/form-data`, field `files`). Per-file status: `ingested`, `duplicate` or `failed` |
| `GET` | `/api/v1/documents` | List indexed documents |
| `DELETE` | `/api/v1/documents/{doc_id}` | Remove a document and its vectors |
| `POST` | `/api/v1/query` | `{"question": "...", "top_k": 4}` returns an answer with citations and sources |
| `GET` | `/api/v1/metrics` | Counters, latency percentiles, cache stats |
| `GET` | `/health` | Liveness, plus provider and index info |

```bash
curl -F files=@solar.pdf -F files=@coffee.pdf localhost:8000/api/v1/documents

curl -X POST localhost:8000/api/v1/query -H 'content-type: application/json' \
     -d '{"question": "How often should the panels be cleaned?"}'
```

```json
{
  "answer": "Maintenance: panels should be cleaned twice a year. [1] ...",
  "citations": [1, 2],
  "sources": [
    {"number": 1, "doc_id": "c89fb31d7aec", "filename": "solar.pdf", "page": 2,
     "score": 0.0976, "snippet": "Maintenance: panels should be cleaned twice a year. ..."}
  ],
  "grounded": true,
  "cached": false,
  "degraded": false,
  "timings_ms": {"retrieval_ms": 1.01, "generation_ms": 11.15}
}
```

Errors share one shape and always carry the request id for tracing:

```json
{"error": {"code": "index_empty", "message": "No documents have been ingested yet...", "request_id": "1d1d4d3e...", "details": {}}}
```

## Configuration

All settings are environment variables with the prefix `RAG_` (see `.env.example`). They are
validated at startup: for example, an OpenAI provider without `OPENAI_API_KEY`, or
`chunk_overlap >= chunk_size`, fails fast.

| Variable | Default | Purpose |
| --- | --- | --- |
| `RAG_LLM_PROVIDER` | `extractive` | `openai` or `extractive` |
| `RAG_EMBEDDING_PROVIDER` | `hashing` | `openai` or `hashing` |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | 1000 / 150 | Chunking (characters) |
| `RAG_DEFAULT_TOP_K` | 4 | Chunks retrieved per question |
| `RAG_MIN_RELEVANCE_SCORE` | 0.05 | Cosine floor; below it the LLM is skipped |
| `RAG_LLM_TIMEOUT_SECONDS` / `RAG_LLM_MAX_RETRIES` | 30 / 2 | Resilience |
| `RAG_CACHE_TTL_SECONDS` / `RAG_CACHE_MAX_ENTRIES` | 3600 / 1024 | Answer cache |
| `RAG_MAX_UPLOAD_MB` / `RAG_MAX_FILES_PER_REQUEST` | 20 / 10 | Upload limits |
| `RAG_LOG_JSON` | `false` | JSON logs (on by default in Docker) |

## Testing

```bash
make test   # pytest with coverage
make lint   # ruff check + format check
```

The tests generate PDFs on the fly and cover: TTL/LRU cache behaviour, retry and backoff,
embeddings, chunking and page numbers, the FAISS store (search, delete, persist and reload),
citation validation, and the full HTTP API. That includes duplicate detection, cache hits and
invalidation, LLM failures and timeouts degrading gracefully, persistence across restarts, and
500s that never leak internals.

## Scaling notes and roadmap

The index and cache live in process memory, so the service runs as **one worker per data
volume**. To scale out:

- Move vectors to a shared store such as pgvector, Qdrant or Pinecone (one new
  `VectorStoreRepository`).
- Move the cache to Redis.
- Move ingestion to a background queue so uploads return `202 Accepted`.

Other next steps: hybrid BM25 + vector retrieval with re-ranking, streaming answers over SSE,
OCR for scanned PDFs, auth and per-tenant indexes, and OpenTelemetry tracing.

## Project structure

```
app/
  main.py              app factory, lifespan, middleware, error handling
  config.py            typed settings (pydantic-settings)
  logging_config.py    structured logging + request-id context
  exceptions.py        domain errors mapped to HTTP codes
  api/                 routes + request/response schemas
  core/                cache, metrics, resilience decorators, embeddings,
                       ingestion, vector store, LCEL chain, LLM providers
  services/            RAGService, document registry, composition root
tests/                 unit + integration tests (pytest, httpx ASGI client)
```

## License

MIT
