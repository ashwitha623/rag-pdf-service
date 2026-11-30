import asyncio

from langchain_core.runnables import RunnableLambda

# ---------------------------------------------------------------- health & ops


async def test_health_reports_providers_and_counts(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["llm_provider"] == "extractive"
    assert body["documents"] == 0


async def test_request_id_is_generated_and_propagated(client):
    assert len((await client.get("/health")).headers["X-Request-ID"]) == 32
    resp = await client.get("/health", headers={"X-Request-ID": "trace-123"})
    assert resp.headers["X-Request-ID"] == "trace-123"


# ---------------------------------------------------------------- documents


async def test_upload_list_and_delete_document(client, upload, solar_pdf):
    resp = await upload(("solar.pdf", solar_pdf))
    assert resp.status_code == 200
    body = resp.json()
    assert body["ingested"] == 1
    doc = body["results"][0]["document"]
    assert doc["pages"] == 2 and doc["chunks"] >= 2

    listed = (await client.get("/api/v1/documents")).json()
    assert [d["doc_id"] for d in listed] == [doc["doc_id"]]

    assert (await client.delete(f"/api/v1/documents/{doc['doc_id']}")).status_code == 204
    assert (await client.get("/api/v1/documents")).json() == []
    missing = await client.delete(f"/api/v1/documents/{doc['doc_id']}")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "document_not_found"


async def test_duplicate_upload_is_detected_by_content_hash(upload, solar_pdf):
    await upload(("solar.pdf", solar_pdf))
    resp = await upload(("renamed-copy.pdf", solar_pdf))
    body = resp.json()
    assert body["duplicates"] == 1 and body["ingested"] == 0


async def test_identical_files_in_one_request_are_embedded_once(upload, solar_pdf):
    body = (await upload(("a.pdf", solar_pdf), ("b.pdf", solar_pdf))).json()
    assert sorted(r["status"] for r in body["results"]) == ["duplicate", "ingested"]


async def test_batch_upload_reports_per_file_failures(upload, solar_pdf, coffee_pdf):
    body = (
        await upload(("solar.pdf", solar_pdf), ("coffee.pdf", coffee_pdf), ("bad.pdf", b"nope"))
    ).json()
    assert (body["ingested"], body["failed"]) == (2, 1)
    bad = next(r for r in body["results"] if r["filename"] == "bad.pdf")
    assert bad["error_code"] == "unsupported_file_type"


async def test_too_many_files_is_rejected(app, upload, solar_pdf):
    app.state.settings.max_files_per_request = 1
    resp = await upload(("a.pdf", solar_pdf), ("b.pdf", solar_pdf))
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "too_many_files"


async def test_index_survives_restart(settings, solar_pdf):
    from app.main import create_app

    first = create_app(settings)
    async with first.router.lifespan_context(first):
        await first.state.service.ingest("solar.pdf", solar_pdf)

    second = create_app(settings)
    async with second.router.lifespan_context(second):
        stats = second.state.service.stats()
        assert stats["documents"] == 1 and stats["vectors"] > 0
        result = await second.state.service.query("How often should panels be cleaned?")
        assert "twice a year" in result.answer


# ---------------------------------------------------------------- querying


async def test_query_returns_cited_answer_from_the_right_document(
    client, upload, solar_pdf, coffee_pdf
):
    await upload(("solar.pdf", solar_pdf), ("coffee.pdf", coffee_pdf))
    resp = await client.post(
        "/api/v1/query", json={"question": "How often should solar panels be cleaned?"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "twice a year" in body["answer"]
    assert body["grounded"] and body["citations"]
    cited = [s for s in body["sources"] if s["number"] in body["citations"]]
    assert ("solar.pdf", 2) in {(s["filename"], s["page"]) for s in cited}
    assert all(s["filename"] == "solar.pdf" for s in cited)
    assert body["cached"] is False and body["degraded"] is False
    assert "retrieval_ms" in body["timings_ms"]


async def test_repeated_question_is_served_from_cache(client, upload, solar_pdf):
    await upload(("solar.pdf", solar_pdf))
    q = {"question": "How often should panels be cleaned?"}
    await client.post("/api/v1/query", json=q)
    # Different casing/whitespace/punctuation should hit the same cache entry.
    second = await client.post(
        "/api/v1/query", json={"question": "  how often should PANELS be cleaned  "}
    )
    assert second.json()["cached"] is True

    metrics = (await client.get("/api/v1/metrics")).json()
    assert metrics["counters"]["llm_calls_total"] == 1
    assert metrics["service"]["cache"]["hits"] == 1


async def test_new_upload_invalidates_cached_answers(client, upload, solar_pdf, coffee_pdf):
    await upload(("solar.pdf", solar_pdf))
    q = {"question": "What pressure is used for espresso?"}
    await client.post("/api/v1/query", json=q)
    await upload(("coffee.pdf", coffee_pdf))
    after = (await client.post("/api/v1/query", json=q)).json()
    assert after["cached"] is False
    assert "nine bars" in after["answer"]


async def test_query_on_empty_index_returns_409(client):
    resp = await client.post("/api/v1/query", json={"question": "anything there?"})
    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "index_empty"


async def test_irrelevant_question_skips_the_llm(client, upload, solar_pdf):
    await upload(("solar.pdf", solar_pdf))
    body = (await client.post("/api/v1/query", json={"question": "zebra xylophone quartz"})).json()
    assert body["grounded"] is False
    metrics = (await client.get("/api/v1/metrics")).json()
    assert metrics["counters"].get("llm_calls_total", 0) == 0


async def test_question_validation(client):
    resp = await client.post("/api/v1/query", json={"question": "  a "})
    assert resp.status_code == 422
    resp = await client.post("/api/v1/query", json={"question": "valid question", "top_k": 99})
    assert resp.status_code == 422


# ---------------------------------------------------------------- resilience


async def test_llm_failure_degrades_gracefully_and_is_not_cached(app, client, upload, solar_pdf):
    await upload(("solar.pdf", solar_pdf))
    calls = 0

    async def broken(_inputs):
        nonlocal calls
        calls += 1
        raise ConnectionError("provider down")

    app.state.service._chain = RunnableLambda(broken)
    q = {"question": "How often should panels be cleaned?"}
    body = (await client.post("/api/v1/query", json=q)).json()
    assert body["degraded"] is True
    assert body["sources"], "retrieved passages are still returned"
    assert calls == 2  # 1 attempt + 1 retry (llm_max_retries=1)

    again = (await client.post("/api/v1/query", json=q)).json()
    assert again["cached"] is False


async def test_llm_timeout_degrades_gracefully(app, client, upload, solar_pdf):
    await upload(("solar.pdf", solar_pdf))
    app.state.settings.llm_timeout_seconds = 0.05

    async def slow(_inputs):
        await asyncio.sleep(1)
        return "too late"

    app.state.service._chain = RunnableLambda(slow)
    body = (
        await client.post("/api/v1/query", json={"question": "How often are panels cleaned?"})
    ).json()
    assert body["degraded"] is True


async def test_unexpected_errors_return_safe_500(app, client, upload, solar_pdf, monkeypatch):
    await upload(("solar.pdf", solar_pdf))

    async def explode(*_a, **_k):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(app.state.service, "query", explode)
    resp = await client.post("/api/v1/query", json={"question": "anything at all"})
    assert resp.status_code == 500
    body = resp.json()["error"]
    assert body["code"] == "internal_error"
    assert "secret" not in body["message"]
    assert body["request_id"] == resp.headers["X-Request-ID"]
