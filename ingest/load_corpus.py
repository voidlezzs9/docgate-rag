from __future__ import annotations

import argparse
import os
import sqlite3
from collections.abc import Callable, Sequence
from pathlib import Path

from dotenv import load_dotenv

from ingest.chunker import DocumentChunk, chunk_file
from retrieval.db import DEFAULT_DB_PATH, delete_doc, get_stats, init_db, insert_chunk

SUPPORTED_SUFFIXES = {".md", ".markdown", ".mdx", ".html", ".htm"}

DEFAULT_VERSIONS: dict[str, str] = {
    "godot": "4.8",
    "blender": "5.1",
    "fastapi": "0.168",
}

EmbedFn = Callable[[Sequence[str]], list[list[float]]]


def make_fastembed_fn(model_name: str = "BAAI/bge-small-en-v1.5") -> EmbedFn:
    """Create a batch embedding callable backed by fastembed."""
    from fastembed import TextEmbedding

    model = TextEmbedding(model_name=model_name)

    def _embed(texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        return [vec.tolist() for vec in model.embed(list(texts))]

    return _embed


def _infer_metadata(file_path: Path, raw_dir: Path) -> tuple[str, str, str]:
    """Infer (framework, engine_version, source_url) from path layout."""
    try:
        rel_parts = file_path.relative_to(raw_dir).parts
        framework = rel_parts[0].lower() if len(rel_parts) > 1 else "general"
    except ValueError:
        framework = file_path.parent.name.lower() or "general"

    version = DEFAULT_VERSIONS.get(framework, "unknown")
    source_url = f"local://{framework}/{file_path.name}"
    return framework, version, source_url


def load_directory(
    raw_dir: str | Path = "data/raw",
    *,
    conn: sqlite3.Connection,
    embed_fn: EmbedFn,
    max_tokens: int = 450,
) -> dict[str, int]:
    """Parse, chunk, embed, and upsert all Markdown/HTML files under raw_dir."""
    root = Path(raw_dir)
    if not root.exists():
        raise FileNotFoundError(f"Corpus directory not found: {root}")

    files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )
    all_chunks: list[DocumentChunk] = []
    seen_doc_ids: set[str] = set()

    for file_path in files:
        framework, version, source_url = _infer_metadata(file_path, root)
        doc_chunks = chunk_file(
            file_path,
            framework=framework,
            engine_version=version,
            source_url=source_url,
            max_tokens=max_tokens,
        )
        for ch in doc_chunks:
            seen_doc_ids.add(ch.doc_id)
        all_chunks.extend(doc_chunks)

    if not all_chunks:
        return {"files": len(files), "docs": 0, "chunks": 0}

    texts_to_embed = [f"{ch.section_path}\n\n{ch.content}" for ch in all_chunks]
    vectors = embed_fn(texts_to_embed)
    if len(vectors) != len(all_chunks):
        raise RuntimeError(
            f"Embedder returned {len(vectors)} vectors for {len(all_chunks)} chunks"
        )

    with conn:
        for doc_id in seen_doc_ids:
            delete_doc(conn, doc_id)
        for ch, vec in zip(all_chunks, vectors, strict=True):
            insert_chunk(
                conn,
                doc_id=ch.doc_id,
                source_url=ch.source_url,
                framework=ch.framework,
                engine_version=ch.engine_version,
                section_path=ch.section_path,
                has_code=ch.has_code,
                content=ch.content,
                token_count=ch.token_count,
                embedding=vec,
            )

    return {"files": len(files), "docs": len(seen_doc_ids), "chunks": len(all_chunks)}


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Load Markdown/HTML docs into DocGate-RAG SQLite.")
    parser.add_argument("--raw-dir", default="data/raw", help="Directory containing raw doc files.")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Path to SQLite database.")
    parser.add_argument(
        "--model",
        default=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        help="fastembed model name.",
    )
    parser.add_argument("--max-tokens", type=int, default=450, help="Target max tokens per chunk.")
    args = parser.parse_args()

    conn = init_db(args.db)
    embed_fn = make_fastembed_fn(args.model)
    summary = load_directory(args.raw_dir, conn=conn, embed_fn=embed_fn, max_tokens=args.max_tokens)
    stats = get_stats(conn)
    conn.close()
    print(f"Loaded {summary['files']} files ({summary['docs']} docs, {summary['chunks']} chunks)")
    print(f"DB stats ({args.db}): {stats}")


if __name__ == "__main__":
    main()
