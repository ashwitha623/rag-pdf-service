"""FastAPI application factory, lifespan, middleware and error handlers."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app import __version__
from app.api.routes import router
from app.config import Settings, get_settings
from app.core.metrics import MetricsRegistry
from app.exceptions import RAGServiceError
from app.logging_config import configure_logging, request_id_ctx
from app.services.factory import build_service

logger = logging.getLogger("app")


def _error(status: int, code: str, message: str, details: dict | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "code": code,
                "message": message,
                "request_id": request_id_ctx.get(),
                "details": details or {},
            }
        },
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)
    metrics = MetricsRegistry()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = build_service(settings, metrics)
        logger.info(
            "service started",
            extra={
                "env": settings.environment,
                "llm": settings.llm_provider,
                "embeddings": settings.embedding_provider,
                **app.state.service.stats(),
            },
        )
        yield
        logger.info("service stopped")

    app = FastAPI(
        title="RAG PDF Service",
        version=__version__,
        description="Upload PDFs, ask questions, get answers with page-level citations.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.metrics = metrics

    @app.middleware("http")
    async def request_context(request: Request, call_next):  # type: ignore[no-untyped-def]
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        token = request_id_ctx.set(request_id)
        start = time.perf_counter()
        status_code = 500
        try:
            try:
                response = await call_next(request)
            except Exception:
                logger.exception("unhandled error")
                # Never leak internals (stack traces, provider messages) to clients.
                response = _error(500, "internal_error", "An unexpected error occurred")
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            elapsed = (time.perf_counter() - start) * 1000
            route = request.scope.get("route")
            # Route template (e.g. /documents/{doc_id}) keeps metric names low-cardinality.
            path = getattr(route, "path", request.url.path)
            metrics.increment(f"http_requests_total{{status={status_code}}}")
            metrics.observe_ms(f"http_latency_ms{{path={path}}}", elapsed)
            logger.info(
                "request completed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status": status_code,
                    "ms": round(elapsed, 1),
                },
            )
            request_id_ctx.reset(token)

    @app.exception_handler(RAGServiceError)
    async def handle_domain_error(_: Request, exc: RAGServiceError) -> JSONResponse:
        return _error(exc.status_code, exc.code, exc.message, exc.details)

    app.include_router(router)
    return app


app = create_app()
