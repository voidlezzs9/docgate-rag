from __future__ import annotations

import math
import os
import sqlite3
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SimpleSpanProcessor

_TRACER_INITIALIZED = False


def init_tracer(service_name: str = "docgate-rag") -> trace.Tracer:
    """Configure OpenTelemetry tracing (OTLP for Arize Phoenix/Langfuse, or optional console)."""
    global _TRACER_INITIALIZED
    if not _TRACER_INITIALIZED:
        provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
        console_enabled = os.getenv("OTEL_CONSOLE_EXPORT", "false").lower() in {"1", "true", "yes"}

        if otlp_endpoint:
            try:
                if otlp_endpoint.startswith("http"):
                    from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                        OTLPSpanExporter as HTTPExporter,
                    )

                    exporter = HTTPExporter(endpoint=otlp_endpoint)
                else:
                    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                        OTLPSpanExporter as GRPCExporter,
                    )

                    exporter = GRPCExporter(endpoint=otlp_endpoint, insecure=True)
                provider.add_span_processor(BatchSpanProcessor(exporter))
            except Exception:
                if console_enabled:
                    provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        elif console_enabled:
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

        trace.set_tracer_provider(provider)
        _TRACER_INITIALIZED = True

    return trace.get_tracer(service_name)


def get_tracer(service_name: str = "docgate-rag") -> trace.Tracer:
    return trace.get_tracer(service_name)


def record_span_metrics(
    span: trace.Span,
    *,
    query_type: str,
    route_model: str,
    mode: str,
    rerank_enabled: bool,
    cache_hit: bool,
    retrieval_ms: float,
    rerank_ms: float,
    ttft_ms: float | None,
    input_tokens: int,
    output_tokens: int,
    est_cost_usd: float,
) -> None:
    span.set_attribute("docgate.query_type", query_type)
    span.set_attribute("docgate.route_model", route_model)
    span.set_attribute("docgate.mode", mode)
    span.set_attribute("docgate.rerank_enabled", rerank_enabled)
    span.set_attribute("docgate.cache_hit", cache_hit)
    span.set_attribute("docgate.retrieval_ms", float(retrieval_ms))
    span.set_attribute("docgate.rerank_ms", float(rerank_ms))
    if ttft_ms is not None:
        span.set_attribute("docgate.ttft_ms", float(ttft_ms))
    span.set_attribute("docgate.input_tokens", int(input_tokens))
    span.set_attribute("docgate.output_tokens", int(output_tokens))
    span.set_attribute("docgate.est_cost_usd", float(est_cost_usd))


def log_query(
    conn: sqlite3.Connection,
    *,
    query: str,
    query_type: str,
    route_model: str,
    rerank_enabled: bool,
    cache_hit: bool,
    retrieval_ms: float,
    rerank_ms: float = 0.0,
    ttft_ms: float | None = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    est_cost_usd: float = 0.0,
) -> int:
    """Persist one request's telemetry record to query_logs."""
    cursor = conn.execute(
        """
        INSERT INTO query_logs (
            query, query_type, route_model, rerank_enabled, cache_hit,
            retrieval_ms, rerank_ms, ttft_ms, input_tokens, output_tokens, est_cost_usd
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            query,
            query_type,
            route_model,
            int(bool(rerank_enabled)),
            int(bool(cache_hit)),
            float(retrieval_ms),
            float(rerank_ms),
            None if ttft_ms is None else float(ttft_ms),
            int(input_tokens),
            int(output_tokens),
            float(est_cost_usd),
        ),
    )
    conn.commit()
    return int(cursor.lastrowid)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 2)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo), 2)


def compute_metrics(conn: sqlite3.Connection) -> dict[str, Any]:
    """Aggregate latency, cache hit rate, and estimated $/1k queries from query_logs."""
    rows = conn.execute(
        """
        SELECT query_type, route_model, cache_hit, retrieval_ms, rerank_ms,
               ttft_ms, input_tokens, output_tokens, est_cost_usd
        FROM query_logs
        """
    ).fetchall()

    total = len(rows)
    if total == 0:
        return {
            "total_queries": 0,
            "cache_hits": 0,
            "cache_hit_rate": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "p50_ttft_ms": 0.0,
            "p95_ttft_ms": 0.0,
            "avg_retrieval_ms": 0.0,
            "avg_rerank_ms": 0.0,
            "total_cost_usd": 0.0,
            "est_cost_per_1k_usd": 0.0,
            "by_model": {},
        }

    latencies = [float(r["retrieval_ms"]) + float(r["rerank_ms"]) for r in rows]
    ttfts = [float(r["ttft_ms"]) for r in rows if r["ttft_ms"] is not None]
    retrievals = [float(r["retrieval_ms"]) for r in rows]
    reranks = [float(r["rerank_ms"]) for r in rows]
    cache_hits = sum(int(r["cache_hit"]) for r in rows)
    total_cost = sum(float(r["est_cost_usd"] or 0.0) for r in rows)

    by_model: dict[str, int] = {}
    for r in rows:
        m = str(r["route_model"])
        by_model[m] = by_model.get(m, 0) + 1

    return {
        "total_queries": total,
        "cache_hits": cache_hits,
        "cache_hit_rate": round(cache_hits / total, 4),
        "p50_latency_ms": _percentile(latencies, 50),
        "p95_latency_ms": _percentile(latencies, 95),
        "p50_ttft_ms": _percentile(ttfts, 50),
        "p95_ttft_ms": _percentile(ttfts, 95),
        "avg_retrieval_ms": round(sum(retrievals) / total, 2),
        "avg_rerank_ms": round(sum(reranks) / total, 2),
        "total_cost_usd": round(total_cost, 6),
        "est_cost_per_1k_usd": round((total_cost / total) * 1000.0, 4),
        "by_model": by_model,
    }
