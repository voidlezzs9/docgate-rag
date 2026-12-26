from __future__ import annotations

import os
import re
import sqlite3
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from retrieval.db import serialize_f32

RetrievalMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank", "gated_hybrid"]
VALID_MODES = frozenset({"bm25", "dense", "hybrid", "hybrid_rerank", "gated_hybrid"})

# Preserve identifier-like tokens (e.g., hint_screen_texture, move_and_slide, @export)
_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

DEFAULT_FLASHRANK_CACHE_DIR = Path(os.getenv("FLASHRANK_CACHE_DIR", "data/.flashrank_cache"))

QueryEmbedFn = Callable[[str], Sequence[float]]
RerankFn = Callable[[str, list["RetrievedChunk"], int], list["RetrievedChunk"]]
ClassifyFn = Callable[[str], tuple[str, str]]


@dataclass
class RetrievedChunk:
    chunk_id: int
    content: str
    section_path: str
    source_url: str
    framework: str
    engine_version: str
    score: float
    doc_id: str = ""
    has_code: bool = False


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    mode: str
    retrieval_ms: float
    rerank_ms: float = 0.0
    effective_mode: str = ""


def reciprocal_rank_fusion(
    bm25_ids: list[int],
    dense_ids: list[int],
    k: int = 60,
    bm25_weight: float = 1.0,
    dense_weight: float = 1.0,
) -> list[tuple[int, float]]:
    scores: dict[int, float] = defaultdict(float)
    for rank, cid in enumerate(bm25_ids, start=1):
        scores[cid] += bm25_weight / (k + rank)
    for rank, cid in enumerate(dense_ids, start=1):
        scores[cid] += dense_weight / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def deduplicate_by_section(
    chunks: list[RetrievedChunk],
    *,
    max_per_section: int | None = 1,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Keep at most max_per_section chunks per (doc_id, section_path) to diversify top-k."""
    if max_per_section is None or max_per_section <= 0:
        return chunks[:top_k] if top_k is not None else chunks

    counts: dict[tuple[str, str], int] = defaultdict(int)
    out: list[RetrievedChunk] = []
    for ch in chunks:
        key = (ch.doc_id or ch.source_url, ch.section_path.strip().lower())
        if counts[key] >= max_per_section:
            continue
        counts[key] += 1
        out.append(ch)
        if top_k is not None and len(out) >= top_k:
            break
    return out


def build_fts_query(query: str) -> str:
    """Convert arbitrary user text into a safe FTS5 MATCH expression."""
    tokens = _FTS_TOKEN_RE.findall(query)
    if not tokens:
        return ""
    unique_tokens = list(dict.fromkeys(tok.lower() for tok in tokens))
    return " OR ".join(f'"{tok}"' for tok in unique_tokens)


def _metadata_where(
    framework: str | None,
    engine_version: str | None,
    alias: str = "c",
) -> tuple[str, list[str]]:
    clauses: list[str] = []
    params: list[str] = []
    if framework:
        clauses.append(f"{alias}.framework = ?")
        params.append(framework)
    if engine_version:
        clauses.append(f"{alias}.engine_version = ?")
        params.append(engine_version)
    if not clauses:
        return "", []
    return " AND " + " AND ".join(clauses), params


def _row_to_chunk(row: sqlite3.Row, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=int(row["id"]),
        doc_id=str(row["doc_id"]),
        content=str(row["content"]),
        section_path=str(row["section_path"]),
        source_url=str(row["source_url"]),
        framework=str(row["framework"]),
        engine_version=str(row["engine_version"]),
        has_code=bool(row["has_code"]),
        score=float(score),
    )


def bm25_search(
    conn: sqlite3.Connection,
    query: str,
    *,
    framework: str | None = None,
    engine_version: str | None = None,
    top_k: int = 20,
) -> list[RetrievedChunk]:
    """Run FTS5 BM25 search with optional framework/engine_version filters."""
    fts_query = build_fts_query(query)
    if not fts_query or top_k <= 0:
        return []

    where_sql, filter_params = _metadata_where(framework, engine_version, alias="c")
    sql = f"""
        SELECT
            c.id, c.doc_id, c.content, c.section_path, c.source_url,
            c.framework, c.engine_version, c.has_code,
            -bm25(chunks_fts, 1.0, 1.5) AS score
        FROM chunks_fts
        JOIN chunks c ON c.id = chunks_fts.rowid
        WHERE chunks_fts MATCH ?{where_sql}
        ORDER BY bm25(chunks_fts, 1.0, 1.5) ASC
        LIMIT ?
    """
    rows = conn.execute(sql, [fts_query, *filter_params, top_k]).fetchall()
    return [_row_to_chunk(row, row["score"]) for row in rows]


def dense_search(
    conn: sqlite3.Connection,
    query_embedding: Sequence[float],
    *,
    framework: str | None = None,
    engine_version: str | None = None,
    top_k: int = 20,
) -> list[RetrievedChunk]:
    """Run sqlite-vec KNN search with optional framework/engine_version filtering."""
    if top_k <= 0:
        return []

    total_vectors = conn.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0]
    if total_vectors == 0:
        return []

    has_filters = bool(framework or engine_version)
    vec_k = total_vectors if has_filters else min(top_k, total_vectors)
    where_sql, filter_params = _metadata_where(framework, engine_version, alias="c")
    query_blob = serialize_f32(query_embedding)

    sql = f"""
        WITH knn AS (
            SELECT chunk_id, distance
            FROM chunk_vectors
            WHERE embedding MATCH ? AND k = ?
        )
        SELECT
            c.id, c.doc_id, c.content, c.section_path, c.source_url,
            c.framework, c.engine_version, c.has_code,
            (1.0 / (1.0 + knn.distance)) AS score
        FROM knn
        JOIN chunks c ON c.id = knn.chunk_id
        WHERE 1 = 1{where_sql}
        ORDER BY knn.distance ASC
        LIMIT ?
    """
    rows = conn.execute(sql, [query_blob, vec_k, *filter_params, top_k]).fetchall()
    return [_row_to_chunk(row, row["score"]) for row in rows]


def fetch_chunks_by_ids(
    conn: sqlite3.Connection,
    chunk_ids: Sequence[int],
) -> dict[int, sqlite3.Row]:
    if not chunk_ids:
        return {}
    placeholders = ",".join("?" for _ in chunk_ids)
    rows = conn.execute(
        f"""
        SELECT id, doc_id, content, section_path, source_url,
               framework, engine_version, has_code
        FROM chunks
        WHERE id IN ({placeholders})
        """,
        list(chunk_ids),
    ).fetchall()
    return {int(row["id"]): row for row in rows}


_DEFAULT_EMBEDDER: QueryEmbedFn | None = None
_DEFAULT_RERANKER: object | None = None


def get_default_embed_fn(model_name: str | None = None) -> QueryEmbedFn:
    """Lazily initialize and cache the fastembed query embedder."""
    global _DEFAULT_EMBEDDER
    if _DEFAULT_EMBEDDER is None:
        from fastembed import TextEmbedding

        resolved_model = model_name or os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
        model = TextEmbedding(model_name=resolved_model)

        def _embed_one(text: str) -> list[float]:
            return next(iter(model.embed([text]))).tolist()

        _DEFAULT_EMBEDDER = _embed_one
    return _DEFAULT_EMBEDDER


def get_default_rerank_fn(
    model_name: str | None = None,
    cache_dir: str | Path | None = None,
) -> RerankFn:
    """Lazily initialize and cache FlashRank using a writable local cache_dir."""
    global _DEFAULT_RERANKER
    if _DEFAULT_RERANKER is None:
        from flashrank import Ranker, RerankRequest

        resolved_cache = Path(cache_dir) if cache_dir is not None else DEFAULT_FLASHRANK_CACHE_DIR
        resolved_cache.mkdir(parents=True, exist_ok=True)
        kwargs: dict[str, object] = {"cache_dir": str(resolved_cache)}
        if model_name:
            kwargs["model_name"] = model_name
        ranker = Ranker(**kwargs)  # type: ignore[arg-type]

        def _rerank(query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
            if not candidates or top_k <= 0:
                return []
            passages = [
                {"id": c.chunk_id, "text": f"{c.section_path}\n\n{c.content}"}
                for c in candidates
            ]
            ranked = ranker.rerank(RerankRequest(query=query, passages=passages))
            by_id = {c.chunk_id: c for c in candidates}
            out: list[RetrievedChunk] = []
            for item in ranked[:top_k]:
                orig = by_id.get(int(item["id"]))
                if orig is None:
                    continue
                out.append(
                    RetrievedChunk(
                        chunk_id=orig.chunk_id,
                        doc_id=orig.doc_id,
                        content=orig.content,
                        section_path=orig.section_path,
                        source_url=orig.source_url,
                        framework=orig.framework,
                        engine_version=orig.engine_version,
                        has_code=orig.has_code,
                        score=float(item["score"]),
                    )
                )
            return out

        _DEFAULT_RERANKER = _rerank
    return _DEFAULT_RERANKER  # type: ignore[return-value]


def _default_classify(query: str) -> tuple[str, str]:
    from app.router import classify_query

    return classify_query(query)


def retrieve(
    conn: sqlite3.Connection,
    query: str,
    *,
    mode: str = "gated_hybrid",
    framework: str | None = None,
    engine_version: str | None = None,
    top_k: int = 5,
    candidate_k: int = 20,
    rrf_k: int = 60,
    bm25_weight: float = 1.0,
    dense_weight: float = 1.0,
    max_per_section: int | None = 1,
    embed_query: QueryEmbedFn | None = None,
    rerank_fn: RerankFn | None = None,
    classify_fn: ClassifyFn | None = None,
) -> RetrievalResult:
    """Execute retrieval: bm25 | dense | hybrid | hybrid_rerank | gated_hybrid."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported retrieval mode {mode!r}; expected one of {sorted(VALID_MODES)}")

    # Resolve gated_hybrid dynamically: rerank only exact_symbol queries.
    effective_mode = mode
    if mode == "gated_hybrid":
        classifier = classify_fn or _default_classify
        query_type, _reason = classifier(query)
        effective_mode = "hybrid_rerank" if query_type == "exact_symbol" else "hybrid"

    pool_k = max(candidate_k, top_k * 2 if max_per_section else top_k)
    t0 = time.perf_counter()

    if effective_mode == "bm25":
        raw_hits = bm25_search(
            conn,
            query,
            framework=framework,
            engine_version=engine_version,
            top_k=pool_k if max_per_section else top_k,
        )
        chunks = deduplicate_by_section(raw_hits, max_per_section=max_per_section, top_k=top_k)
        return RetrievalResult(
            chunks=chunks,
            mode=mode,
            effective_mode=effective_mode,
            retrieval_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    embedder = embed_query or get_default_embed_fn()
    query_vec = embedder(query)

    if effective_mode == "dense":
        raw_hits = dense_search(
            conn,
            query_vec,
            framework=framework,
            engine_version=engine_version,
            top_k=pool_k if max_per_section else top_k,
        )
        chunks = deduplicate_by_section(raw_hits, max_per_section=max_per_section, top_k=top_k)
        return RetrievalResult(
            chunks=chunks,
            mode=mode,
            effective_mode=effective_mode,
            retrieval_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    bm25_hits = bm25_search(
        conn,
        query,
        framework=framework,
        engine_version=engine_version,
        top_k=pool_k,
    )
    dense_hits = dense_search(
        conn,
        query_vec,
        framework=framework,
        engine_version=engine_version,
        top_k=pool_k,
    )
    fused = reciprocal_rank_fusion(
        [c.chunk_id for c in bm25_hits],
        [c.chunk_id for c in dense_hits],
        k=rrf_k,
        bm25_weight=bm25_weight,
        dense_weight=dense_weight,
    )

    rows_by_id = fetch_chunks_by_ids(conn, [cid for cid, _ in fused[: pool_k * 2]])
    fused_chunks = [
        _row_to_chunk(rows_by_id[cid], score)
        for cid, score in fused
        if cid in rows_by_id
    ]
    deduped = deduplicate_by_section(
        fused_chunks,
        max_per_section=max_per_section,
        top_k=pool_k if effective_mode == "hybrid_rerank" else top_k,
    )
    retrieval_ms = round((time.perf_counter() - t0) * 1000, 2)

    if effective_mode == "hybrid":
        return RetrievalResult(
            chunks=deduped,
            mode=mode,
            effective_mode=effective_mode,
            retrieval_ms=retrieval_ms,
        )

    reranker = rerank_fn or get_default_rerank_fn()
    tr0 = time.perf_counter()
    reranked = reranker(query, deduped, top_k)
    rerank_ms = round((time.perf_counter() - tr0) * 1000, 2)
    return RetrievalResult(
        chunks=reranked,
        mode=mode,
        effective_mode=effective_mode,
        retrieval_ms=retrieval_ms,
        rerank_ms=rerank_ms,
    )
