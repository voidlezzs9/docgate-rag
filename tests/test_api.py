from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.main import (
    Settings,
    app,
    get_db_conn,
    get_embed_fn,
    get_llm_streamer,
    get_rerank_fn,
    get_settings,
)
from app.router import StreamChunk, build_grounded_prompt, select_route
from retrieval.cache import ensure_cache_table
from retrieval.db import EMBEDDING_DIM, init_db, insert_chunk


def _fake_embed(text: str) -> list[float]:
    vec = [0.0] * EMBEDDING_DIM
    lower = text.lower()
    if "screen" in lower or "shader" in lower or "hint_screen_texture" in lower:
        vec[0] = 1.0
    if "replace" in lower or "godot" in lower:
        vec[1] = 0.25
    if "lifespan" in lower or "fastapi" in lower or "asynccontextmanager" in lower:
        vec[2] = 1.0
    if "vs" in lower or "compare" in lower or "tradeoff" in lower:
        vec[3] = 0.5
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        vec[9] = 1.0
        return vec
    return [v / norm for v in vec]


def _parse_sse(body: str) -> list[dict]:
    events = []
    for line in body.splitlines():
        if line.startswith("data: "):
            events.append(json.loads(line[6:]))
    return events


@pytest.fixture()
def api_env(tmp_path: Path):
    db_file = tmp_path / "api_test.db"
    conn = init_db(db_file)
    ensure_cache_table(conn)

    gd_id = insert_chunk(
        conn,
        doc_id="godot-shading",
        source_url="https://docs.godotengine.org/en/4.8/shaders.html",
        framework="godot",
        engine_version="4.8",
        section_path="Shading > Screen Texture",
        has_code=True,
        content="Use hint_screen_texture with SCREEN_UV instead of SCREEN_TEXTURE in Godot 4.",
        token_count=14,
        embedding=_fake_embed("hint_screen_texture SCREEN_UV shader godot"),
    )
    fa_id = insert_chunk(
        conn,
        doc_id="fastapi-lifespan",
        source_url="https://fastapi.tiangolo.com/advanced/events/",
        framework="fastapi",
        engine_version="0.168",
        section_path="Lifespan > asynccontextmanager",
        has_code=True,
        content="Use asynccontextmanager with lifespan parameter instead of on_event.",
        token_count=12,
        embedding=_fake_embed("lifespan asynccontextmanager fastapi"),
    )
    conn.commit()
    conn.close()

    call_log: list[dict] = []

    def _fake_llm(*, model, system_prompt, user_prompt, chunks, api_key=None):
        call_log.append({"model": model, "system": system_prompt, "user": user_prompt})
        cid = chunks[0].chunk_id
        yield StreamChunk(text=f"Use `hint_screen_texture` [{cid}] ")
        yield StreamChunk(text="with `SCREEN_UV`.", input_tokens=120, output_tokens=30, done=True)

    def _override_settings():
        return Settings(
            db_path=str(db_file),
            fast_model="gemini-4-neon",
            strong_model="gemini-4-strong-test",
            enable_reranker=False,
            cache_similarity_threshold=0.94,
            gemini_api_key="test-key",
        )

    def _override_conn():
        from retrieval.db import connect

        c = connect(db_file, check_same_thread=False)
        try:
            yield c
        finally:
            c.close()

    app.dependency_overrides[get_settings] = _override_settings
    app.dependency_overrides[get_db_conn] = _override_conn
    app.dependency_overrides[get_embed_fn] = lambda: _fake_embed
    app.dependency_overrides[get_rerank_fn] = lambda: (lambda _q, cands, k: cands[:k])
    app.dependency_overrides[get_llm_streamer] = lambda: _fake_llm

    yield {"db_file": db_file, "call_log": call_log, "gd_id": gd_id, "fa_id": fa_id}

    app.dependency_overrides.clear()


def test_router_classification_and_grounding_prompt():
    fast = select_route(
        "Which shader hint replaces SCREEN_TEXTURE in Godot 4?",
        fast_model="fast-m",
        strong_model="strong-m",
    )
    assert fast.query_type == "exact_symbol"
    assert fast.route_model == "fast-m"

    strong = select_route(
        "How should I compare and architect async lifespan pooling vs per-request dependencies?",
        fast_model="fast-m",
        strong_model="strong-m",
    )
    assert strong.query_type == "multi_hop_synthesis"
    assert strong.route_model == "strong-m"

    sys_prompt, user_prompt = build_grounded_prompt("test question", [])
    assert "[42]" in sys_prompt
    assert "I do not have enough information" in sys_prompt
    assert "no matching documentation chunks" in user_prompt


@pytest.mark.asyncio
async def test_health_endpoint(api_env):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["db_stats"]["chunks"] == 2


@pytest.mark.asyncio
async def test_query_sse_citations_cache_and_metrics(api_env):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # 1) Cache MISS on Godot 4.8 exact_symbol query
        r1 = await client.post(
            "/query",
            json={
                "query": "Which shader hint replaces SCREEN_TEXTURE in Godot?",
                "framework": "godot",
                "engine_version": "4.8",
                "mode": "hybrid",
                "top_k": 2,
            },
        )
        assert r1.status_code == 200
        assert r1.headers["content-type"].startswith("text/event-stream")
        ev1 = _parse_sse(r1.text)
        assert ev1[-1] == {"type": "done"}
        tokens1 = "".join(e["text"] for e in ev1 if e["type"] == "token")
        meta1 = next(e for e in ev1 if e["type"] == "meta")

        assert re.search(rf"\[{api_env['gd_id']}\]", tokens1)
        assert meta1["cache_hit"] is False
        assert meta1["query_type"] == "exact_symbol"
        assert meta1["route_model"] == "gemini-4-neon"
        assert meta1["citations"][0]["chunk_id"] == api_env["gd_id"]
        assert meta1["input_tokens"] == 120
        assert meta1["output_tokens"] == 30
        assert meta1["est_cost_usd"] > 0
        assert len(api_env["call_log"]) == 1

        # 2) Semantic cache HIT on nearly identical Godot 4.8 query
        r2 = await client.post(
            "/query",
            json={
                "query": "Which shader hint replaces SCREEN_TEXTURE in Godot 4?",
                "framework": "godot",
                "engine_version": "4.8",
                "mode": "hybrid",
                "top_k": 2,
            },
        )
        ev2 = _parse_sse(r2.text)
        meta2 = next(e for e in ev2 if e["type"] == "meta")
        assert meta2["cache_hit"] is True
        assert meta2["cache_similarity"] >= 0.94
        assert meta2["est_cost_usd"] == 0.0
        assert len(api_env["call_log"]) == 1  # LLM NOT called on cache hit

        # 3) Scope isolation: different framework/version MUST miss cache
        r3 = await client.post(
            "/query",
            json={
                "query": "Which shader hint replaces SCREEN_TEXTURE in Godot 4?",
                "framework": "fastapi",
                "engine_version": "0.168",
                "mode": "hybrid",
                "top_k": 2,
            },
        )
        ev3 = _parse_sse(r3.text)
        meta3 = next(e for e in ev3 if e["type"] == "meta")
        assert meta3["cache_hit"] is False
        assert len(api_env["call_log"]) == 2

        # 4) Verify query_logs persistence & /metrics aggregation
        metrics_resp = await client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics = metrics_resp.json()
        assert metrics["total_queries"] == 3
        assert metrics["cache_hits"] == 1
        assert math.isclose(metrics["cache_hit_rate"], 1 / 3, abs_tol=1e-3)
        assert metrics["p50_latency_ms"] >= 0
        assert metrics["p95_latency_ms"] >= metrics["p50_latency_ms"]
        assert metrics["est_cost_per_1k_usd"] > 0

        # 5) Invalid mode returns 400
        bad = await client.post("/query", json={"query": "test", "mode": "bogus"})
        assert bad.status_code == 400


@pytest.mark.asyncio
async def test_strong_model_fallback_and_no_refusal_caching(api_env):
    attempts: list[str] = []

    def _flaky_strong_llm(*, model, system_prompt, user_prompt, chunks, api_key=None):
        attempts.append(model)
        if model == "gemini-4-strong-test":
            raise RuntimeError("503 UNAVAILABLE")
        cid = chunks[0].chunk_id
        yield StreamChunk(text=f"Fallback answer with citation [{cid}].", input_tokens=90, output_tokens=20, done=True)

    app.dependency_overrides[get_llm_streamer] = lambda: _flaky_strong_llm

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/query",
            json={
                "query": "How should I compare and architect async lifespan pooling vs per-request dependencies?",
                "framework": "fastapi",
                "engine_version": "0.168",
                "mode": "hybrid",
                "top_k": 2,
            },
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        meta = next(e for e in events if e["type"] == "meta")
        assert attempts == ["gemini-4-strong-test", "gemini-4-neon"]
        assert meta["route_model"] == "gemini-4-neon"
        assert meta["fallback_used"] is True
        assert events[-1] == {"type": "done"}

    # Verify refusals are NOT cached in semantic_cache
    refusal_calls = 0

    def _refusal_llm(*, model, system_prompt, user_prompt, chunks, api_key=None):
        nonlocal refusal_calls
        refusal_calls += 1
        yield StreamChunk(
            text="I do not have enough information in the provided documentation to answer this accurately.",
            input_tokens=80,
            output_tokens=15,
            done=True,
        )

    app.dependency_overrides[get_llm_streamer] = lambda: _refusal_llm

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        payload = {
            "query": "Which shader hint is used for something undocumented in Godot 4?",
            "framework": "godot",
            "engine_version": "4.8",
            "mode": "hybrid",
            "top_k": 2,
        }
        r1 = await client.post("/query", json=payload)
        r2 = await client.post("/query", json=payload)
        meta2 = next(e for e in _parse_sse(r2.text) if e["type"] == "meta")
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert meta2["cache_hit"] is False
        assert refusal_calls == 2
