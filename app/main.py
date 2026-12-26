from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable, Generator, Iterator
from contextlib import asynccontextmanager
from typing import Any

from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.router import (
    StreamChunk,
    build_grounded_prompt,
    estimate_cost_usd,
    select_route,
    stream_gemini_answer,
)
from app.telemetry import compute_metrics, get_tracer, init_tracer, log_query, record_span_metrics
from retrieval.cache import ensure_cache_table, lookup_cache, store_cache
from retrieval.db import connect, get_stats, init_db
from retrieval.hybrid import (
    VALID_MODES,
    QueryEmbedFn,
    RerankFn,
    RetrievedChunk,
    get_default_embed_fn,
    get_default_rerank_fn,
    retrieve,
)

LLMStreamFn = Callable[..., Iterator[StreamChunk]]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    gemini_api_key: str | None = None
    openai_api_key: str | None = None
    fast_model: str = "gemini-4-neon"
    strong_model: str = "gemini-4-neon"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    db_path: str = "data/docgate.db"
    enable_reranker: bool = True
    cache_similarity_threshold: float = 0.94
    rrf_k: int = 60
    candidate_k: int = 20


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    framework: str | None = None        # e.g. "godot", "blender", "fastapi"
    engine_version: str | None = None   # e.g. "4.8", "5.1", "0.168"
    mode: str | None = None             # bm25 | dense | hybrid | hybrid_rerank | gated_hybrid
    top_k: int = Field(default=5, ge=1, le=20)
    use_cache: bool = True


def get_settings() -> Settings:
    return Settings()


def get_db_conn(settings: Settings = Depends(get_settings)) -> Generator[sqlite3.Connection, None, None]:
    conn = connect(settings.db_path, check_same_thread=False)
    try:
        yield conn
    finally:
        conn.close()


def get_embed_fn(settings: Settings = Depends(get_settings)) -> QueryEmbedFn:
    return get_default_embed_fn(settings.embedding_model)


def get_rerank_fn() -> RerankFn | None:
    return None


def get_llm_streamer() -> LLMStreamFn:
    return stream_gemini_answer


def _format_citations(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": ch.chunk_id,
            "doc_id": ch.doc_id,
            "framework": ch.framework,
            "engine_version": ch.engine_version,
            "section_path": ch.section_path,
            "source_url": ch.source_url,
            "score": round(ch.score, 4),
        }
        for ch in chunks
    ]


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    init_tracer("docgate-rag")
    conn = init_db(settings.db_path)
    ensure_cache_table(conn)
    conn.close()
    yield


DEMO_UI_PATH = Path(__file__).resolve().parent.parent / "ui" / "demo.html"

app = FastAPI(title="DocGate-RAG", version="0.4.0", lifespan=lifespan)


@app.get("/")
async def demo_ui():
    if not DEMO_UI_PATH.exists():
        raise HTTPException(status_code=404, detail="Demo UI not found")
    return FileResponse(DEMO_UI_PATH, media_type="text/html")


@app.get("/health")
async def health(conn: sqlite3.Connection = Depends(get_db_conn)):
    ensure_cache_table(conn)
    return {"status": "ok", "db_stats": get_stats(conn)}


@app.get("/metrics")
async def metrics(conn: sqlite3.Connection = Depends(get_db_conn)):
    return compute_metrics(conn)


@app.post("/query")
async def query_docs(
    req: QueryRequest,
    settings: Settings = Depends(get_settings),
    conn: sqlite3.Connection = Depends(get_db_conn),
    embed_fn: QueryEmbedFn = Depends(get_embed_fn),
    rerank_fn: RerankFn | None = Depends(get_rerank_fn),
    llm_streamer: LLMStreamFn = Depends(get_llm_streamer),
):
    effective_mode = req.mode or ("gated_hybrid" if settings.enable_reranker else "hybrid")
    if effective_mode not in VALID_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported mode {effective_mode!r}; expected one of {sorted(VALID_MODES)}",
        )

    tracer = get_tracer("docgate-rag")

    async def event_stream():
        t_start = time.perf_counter()
        decision = select_route(
            req.query,
            fast_model=settings.fast_model,
            strong_model=settings.strong_model,
        )

        with tracer.start_as_current_span("docgate.query") as span:
            span.set_attribute("docgate.framework", req.framework or "all")
            span.set_attribute("docgate.engine_version", req.engine_version or "all")

            # Compute query embedding once when semantic cache or vector search needs it.
            needs_embedding = req.use_cache or effective_mode != "bm25"
            query_vec = embed_fn(req.query) if needs_embedding else None

            # 1) Semantic cache check scoped by framework + engine_version + mode
            cache_hit = None
            if req.use_cache and query_vec is not None:
                with tracer.start_as_current_span("docgate.cache_lookup"):
                    cache_hit = lookup_cache(
                        conn,
                        query_vec,
                        framework=req.framework,
                        engine_version=req.engine_version,
                        mode=effective_mode,
                        threshold=settings.cache_similarity_threshold,
                    )

            if cache_hit is not None:
                cache_ms = round((time.perf_counter() - t_start) * 1000, 2)
                yield _sse({"type": "token", "text": cache_hit.response_text})
                meta = {
                    "type": "meta",
                    "query_type": decision.query_type,
                    "route_model": cache_hit.route_model,
                    "mode": effective_mode,
                    "cache_hit": True,
                    "cache_similarity": cache_hit.similarity,
                    "retrieval_ms": cache_ms,
                    "rerank_ms": 0.0,
                    "ttft_ms": cache_ms,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "est_cost_usd": 0.0,
                    "citations": cache_hit.citations,
                }
                record_span_metrics(
                    span,
                    query_type=decision.query_type,
                    route_model=cache_hit.route_model,
                    mode=effective_mode,
                    rerank_enabled=(effective_mode == "hybrid_rerank"),
                    cache_hit=True,
                    retrieval_ms=cache_ms,
                    rerank_ms=0.0,
                    ttft_ms=cache_ms,
                    input_tokens=0,
                    output_tokens=0,
                    est_cost_usd=0.0,
                )
                log_query(
                    conn,
                    query=req.query,
                    query_type=decision.query_type,
                    route_model=cache_hit.route_model,
                    rerank_enabled=(effective_mode == "hybrid_rerank"),
                    cache_hit=True,
                    retrieval_ms=cache_ms,
                    rerank_ms=0.0,
                    ttft_ms=cache_ms,
                    input_tokens=0,
                    output_tokens=0,
                    est_cost_usd=0.0,
                )
                yield _sse(meta)
                yield _sse({"type": "done"})
                return

            # 2) Hybrid / BM25 / Dense retrieval (with optional CPU rerank)
            with tracer.start_as_current_span("docgate.retrieve"):
                res = retrieve(
                    conn,
                    req.query,
                    mode=effective_mode,
                    framework=req.framework,
                    engine_version=req.engine_version,
                    top_k=req.top_k,
                    candidate_k=settings.candidate_k,
                    rrf_k=settings.rrf_k,
                    embed_query=(lambda _q: query_vec) if query_vec is not None else embed_fn,
                    rerank_fn=rerank_fn,
                )

            citations = _format_citations(res.chunks)
            system_prompt, user_prompt = build_grounded_prompt(req.query, res.chunks)

            # 3) Stream grounded answer from routed model (with automatic fallback to fast_model on 5xx/overload)
            answer_parts: list[str] = []
            ttft_ms: float | None = None
            input_tokens = 0
            output_tokens = 0
            actual_model = decision.route_model
            fallback_used = False

            with tracer.start_as_current_span("docgate.generate") as gen_span:
                models_to_try = [decision.route_model]
                if settings.fast_model and settings.fast_model != decision.route_model:
                    models_to_try.append(settings.fast_model)

                last_error: Exception | None = None
                for attempt_idx, candidate_model in enumerate(models_to_try):
                    try:
                        actual_model = candidate_model
                        if attempt_idx > 0:
                            fallback_used = True
                            gen_span.set_attribute("docgate.fallback_model", candidate_model)
                        for chunk in llm_streamer(
                            model=candidate_model,
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                            chunks=res.chunks,
                            api_key=settings.gemini_api_key,
                        ):
                            if chunk.text:
                                if ttft_ms is None:
                                    ttft_ms = round((time.perf_counter() - t_start) * 1000, 2)
                                answer_parts.append(chunk.text)
                                yield _sse({"type": "token", "text": chunk.text})
                            if chunk.input_tokens:
                                input_tokens = chunk.input_tokens
                            if chunk.output_tokens:
                                output_tokens = chunk.output_tokens
                        last_error = None
                        break
                    except Exception as exc:
                        last_error = exc
                        # Only fall back if nothing has been streamed to the client yet.
                        if answer_parts:
                            break
                        continue

                if last_error is not None and not answer_parts:
                    err_msg = f"LLM provider error ({actual_model}): {last_error}"
                    gen_span.set_attribute("docgate.error", err_msg[:300])
                    yield _sse({"type": "error", "message": err_msg})
                    yield _sse({"type": "done"})
                    return

            full_answer = "".join(answer_parts)
            est_cost = estimate_cost_usd(actual_model, input_tokens, output_tokens)
            is_refusal = full_answer.strip().startswith(
                "I do not have enough information in the provided documentation"
            )

            # Store in semantic cache (skip placeholder missing-key notices and refusals)
            if (
                req.use_cache
                and query_vec is not None
                and full_answer
                and not full_answer.startswith("GEMINI_API_KEY is not configured")
                and not is_refusal
            ):
                store_cache(
                    conn,
                    query=req.query,
                    query_embedding=query_vec,
                    response_text=full_answer,
                    citations=citations,
                    route_model=actual_model,
                    framework=req.framework,
                    engine_version=req.engine_version,
                    mode=effective_mode,
                )

            rerank_used = res.effective_mode == "hybrid_rerank"
            record_span_metrics(
                span,
                query_type=decision.query_type,
                route_model=actual_model,
                mode=res.effective_mode or effective_mode,
                rerank_enabled=rerank_used,
                cache_hit=False,
                retrieval_ms=res.retrieval_ms,
                rerank_ms=res.rerank_ms,
                ttft_ms=ttft_ms,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                est_cost_usd=est_cost,
            )
            log_query(
                conn,
                query=req.query,
                query_type=decision.query_type,
                route_model=actual_model,
                rerank_enabled=rerank_used,
                cache_hit=False,
                retrieval_ms=res.retrieval_ms,
                rerank_ms=res.rerank_ms,
                ttft_ms=ttft_ms,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                est_cost_usd=est_cost,
            )

            yield _sse(
                {
                    "type": "meta",
                    "query_type": decision.query_type,
                    "route_model": actual_model,
                    "fallback_used": fallback_used,
                    "mode": effective_mode,
                    "effective_mode": res.effective_mode or effective_mode,
                    "cache_hit": False,
                    "cache_similarity": None,
                    "retrieval_ms": res.retrieval_ms,
                    "rerank_ms": res.rerank_ms,
                    "ttft_ms": ttft_ms,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "est_cost_usd": est_cost,
                    "citations": citations,
                }
            )
            yield _sse({"type": "done"})

    return StreamingResponse(event_stream(), media_type="text/event-stream")
