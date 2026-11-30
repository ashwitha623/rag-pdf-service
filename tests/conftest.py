from __future__ import annotations

import io
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from reportlab.pdfgen import canvas

from app.config import Settings
from app.main import create_app

SOLAR_PAGES = [
    [
        "Solar panels convert sunlight into electricity using photovoltaic cells.",
        "A typical residential system is rated at six kilowatts.",
    ],
    [
        "Maintenance: panels should be cleaned twice a year.",
        "Inverters usually need replacement after ten to fifteen years.",
    ],
]
COFFEE_PAGES = [
    [
        "Espresso is brewed by forcing hot water through finely ground coffee.",
        "The ideal extraction pressure is nine bars.",
    ]
]


def build_pdf(pages: list[list[str]]) -> bytes:
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf)
    for lines in pages:
        y = 800
        for line in lines:
            pdf.drawString(50, y, line)
            y -= 18
        pdf.showPage()
    pdf.save()
    return buf.getvalue()


@pytest.fixture
def make_pdf() -> Callable[[list[list[str]]], bytes]:
    return build_pdf


@pytest.fixture
def solar_pdf() -> bytes:
    return build_pdf(SOLAR_PAGES)


@pytest.fixture
def coffee_pdf() -> bytes:
    return build_pdf(COFFEE_PAGES)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        environment="test",
        data_dir=tmp_path / "data",
        llm_provider="extractive",
        embedding_provider="hashing",
        llm_timeout_seconds=2,
        llm_max_retries=1,
        log_level="WARNING",
    )


@pytest.fixture
async def app(settings: Settings) -> AsyncIterator[FastAPI]:
    application = create_app(settings)
    async with application.router.lifespan_context(application):  # runs startup/shutdown
        yield application


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.fixture
def upload(client: httpx.AsyncClient):
    async def _upload(*files: tuple[str, bytes]) -> httpx.Response:
        payload = [("files", (name, data, "application/pdf")) for name, data in files]
        return await client.post("/api/v1/documents", files=payload)

    return _upload
