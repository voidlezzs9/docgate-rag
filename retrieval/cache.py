from __future__ import annotations

import json
import math
import sqlite3
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from retrieval.db import EMBEDDING_DIM, serialize_f32

_CACHE_DDL = """
CREATE TABLE IF NOT EXISTS semantic_cache (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT NOT NULL,
    framework TEXT,
    engine_version TEXT,
    mode TEXT NOT NULL DEFAULT 'hybrid',
    embedding BLOB NOT NULL,
    response_text TEXT NOT NULL,
    citations_json TEXT NOT NULL,
    route_model TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_semantic_cache_scope
    ON semantic_cache (framework, engine_version, mode);
"""


@dataclass(frozen=True)
class CacheHit:
    cache_id: int
    query: str
    response_text: str
    citations: list[dict[str, Any]]
    route_model: str
    similarity: float


def ensure_cache_table(conn: sqlite3.Connection) -> None:
    """Create semantic_cache table if it does not exist yet on an existing DB."""
    conn.executescript(_CACHE_DDL)
    conn.commit()


def _deserialize_f32(blob: bytes) -> tuple[float, ...]:
    count = len(blob) // 4
    return struct.unpack(f"<{count}f", blob)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def lookup_cache(
    conn: sqlite3.Connection,
    query_embedding: Sequence[float],
    *,
    framework: str | None = None,
    engine_version: str | None = None,
    mode: str = "hybrid",
    threshold: float = 0.94,
) -> CacheHit | None:
    """Return the closest cached entry within (framework, engine_version, mode) >= threshold."""
    ensure_cache_table(conn)
    rows = conn.execute(
        """
        SELECT id, query, embedding, response_text, citations_json, route_model
        FROM semantic_cache
        WHERE framework IS ? AND engine_version IS ? AND mode = ?
        ORDER BY id DESC
        """,
        (framework, engine_version, mode),
    ).fetchall()

    best: CacheHit | None = None
    best_sim = -1.0
    for row in rows:
        cached_vec = _deserialize_f32(row["embedding"])
        if len(cached_vec) != len(query_embedding):
            continue
        sim = cosine_similarity(query_embedding, cached_vec)
        if sim >= threshold and sim > best_sim:
            best_sim = sim
            best = CacheHit(
                cache_id=int(row["id"]),
                query=str(row["query"]),
                response_text=str(row["response_text"]),
                citations=json.loads(row["citations_json"]),
                route_model=str(row["route_model"]),
                similarity=round(sim, 6),
            )
    return best


def store_cache(
    conn: sqlite3.Connection,
    *,
    query: str,
    query_embedding: Sequence[float],
    response_text: str,
    citations: list[dict[str, Any]],
    route_model: str,
    framework: str | None = None,
    engine_version: str | None = None,
    mode: str = "hybrid",
    expected_dim: int | None = EMBEDDING_DIM,
) -> int:
    """Persist a grounded response and its query embedding in semantic_cache."""
    ensure_cache_table(conn)
    blob = serialize_f32(query_embedding, expected_dim=expected_dim)
    cursor = conn.execute(
        """
        INSERT INTO semantic_cache (
            query, framework, engine_version, mode, embedding,
            response_text, citations_json, route_model
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            query,
            framework,
            engine_version,
            mode,
            blob,
            response_text,
            json.dumps(citations),
            route_model,
        ),
    )
    conn.commit()
    return int(cursor.lastrowid)
