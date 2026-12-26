from __future__ import annotations

import os
import sqlite3
import struct
from collections.abc import Sequence
from pathlib import Path

import sqlite_vec

EMBEDDING_DIM = 384
DEFAULT_DB_PATH = Path(os.getenv("DB_PATH", "data/docgate.db"))
SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def serialize_f32(vector: Sequence[float], expected_dim: int | None = EMBEDDING_DIM) -> bytes:
    """Serialize a float sequence to little-endian float32 bytes for sqlite-vec."""
    if expected_dim is not None and len(vector) != expected_dim:
        raise ValueError(f"Expected vector of length {expected_dim}, got {len(vector)}")
    return struct.pack(f"<{len(vector)}f", *vector)


def connect(db_path: str | Path = DEFAULT_DB_PATH, *, check_same_thread: bool = True) -> sqlite3.Connection:
    """Open a SQLite connection with sqlite-vec loaded and row dict access."""
    target = str(db_path)
    if target != ":memory:":
        Path(target).parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(target, check_same_thread=check_same_thread)
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    try:
        sqlite_vec.load(conn)
    finally:
        conn.enable_load_extension(False)

    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Create/open the DocGate-RAG database and apply retrieval/schema.sql."""
    conn = connect(db_path)
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    conn.executescript(schema_sql)
    conn.commit()
    return conn


def delete_doc(conn: sqlite3.Connection, doc_id: str) -> int:
    """Remove all chunks (and synced FTS5 + vec0 rows) for a given doc_id."""
    conn.execute(
        "DELETE FROM chunk_vectors WHERE chunk_id IN (SELECT id FROM chunks WHERE doc_id = ?)",
        (doc_id,),
    )
    cursor = conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
    return cursor.rowcount


def insert_chunk(
    conn: sqlite3.Connection,
    *,
    doc_id: str,
    source_url: str,
    framework: str,
    engine_version: str,
    section_path: str,
    has_code: bool | int,
    content: str,
    token_count: int,
    embedding: Sequence[float] | None = None,
) -> int:
    """Insert a chunk into chunks (FTS5 syncs via trigger) and optionally chunk_vectors."""
    cursor = conn.execute(
        """
        INSERT INTO chunks (
            doc_id, source_url, framework, engine_version,
            section_path, has_code, content, token_count
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            doc_id,
            source_url,
            framework,
            engine_version,
            section_path,
            int(bool(has_code)),
            content,
            token_count,
        ),
    )
    chunk_id = int(cursor.lastrowid)
    if embedding is not None:
        conn.execute(
            "INSERT INTO chunk_vectors (chunk_id, embedding) VALUES (?, ?)",
            (chunk_id, serialize_f32(embedding)),
        )
    return chunk_id


def get_stats(conn: sqlite3.Connection) -> dict[str, int]:
    """Return row counts for the core DocGate-RAG tables."""
    return {
        "chunks": conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
        "chunks_fts": conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0],
        "chunk_vectors": conn.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0],
        "query_logs": conn.execute("SELECT COUNT(*) FROM query_logs").fetchone()[0],
    }
