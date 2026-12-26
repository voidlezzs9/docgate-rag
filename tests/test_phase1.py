from __future__ import annotations

import math
from pathlib import Path

import pytest

from ingest.chunker import chunk_document
from ingest.load_corpus import load_directory
from retrieval.db import EMBEDDING_DIM, delete_doc, get_stats, init_db, insert_chunk
from retrieval.hybrid import (
    RetrievedChunk,
    bm25_search,
    build_fts_query,
    dense_search,
    reciprocal_rank_fusion,
    retrieve,
)


def _basis_vec(index: int, value: float = 1.0) -> list[float]:
    vec = [0.0] * EMBEDDING_DIM
    vec[index % EMBEDDING_DIM] = value
    return vec


def _make_fake_embedder(text: str) -> list[float]:
    """Deterministic orthogonal-ish 384-dim unit vector for offline unit tests."""
    vec = [0.0] * EMBEDDING_DIM
    lower = text.lower()
    keywords = {
        "hint_screen_texture": 0,
        "screen_texture": 0,
        "shader": 0,
        "move_and_slide": 1,
        "characterbody2d": 1,
        "lifespan": 2,
        "asynccontextmanager": 2,
        "streamingresponse": 3,
        "sse": 3,
        "depends": 4,
    }
    for kw, idx in keywords.items():
        if kw in lower:
            vec[idx] += 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        vec[10] = 1.0
        return vec
    return [v / norm for v in vec]


def test_schema_init_and_fts_triggers():
    conn = init_db(":memory:")
    stats = get_stats(conn)
    assert stats == {"chunks": 0, "chunks_fts": 0, "chunk_vectors": 0, "query_logs": 0}

    cid = insert_chunk(
        conn,
        doc_id="gd-shader",
        source_url="https://example.com/shader",
        framework="godot",
        engine_version="4.8",
        section_path="Shading > Screen",
        has_code=True,
        content="Use hint_screen_texture with SCREEN_UV in canvas_item shaders.",
        token_count=12,
        embedding=_basis_vec(0),
    )
    assert get_stats(conn) == {
        "chunks": 1,
        "chunks_fts": 1,
        "chunk_vectors": 1,
        "query_logs": 0,
    }

    # Verify UPDATE trigger keeps FTS5 synced
    conn.execute("UPDATE chunks SET content = ? WHERE id = ?", ("Updated depth_texture sample.", cid))
    assert bm25_search(conn, "hint_screen_texture") == []
    hits = bm25_search(conn, "depth_texture")
    assert len(hits) == 1 and hits[0].chunk_id == cid

    # Verify DELETE trigger + vector cleanup
    deleted = delete_doc(conn, "gd-shader")
    assert deleted == 1
    assert get_stats(conn)["chunks"] == 0
    assert get_stats(conn)["chunks_fts"] == 0
    assert get_stats(conn)["chunk_vectors"] == 0
    conn.close()


def test_markdown_chunker_never_splits_fenced_code_blocks():
    long_code_lines = [f"    var x_{i}: int = {i}" for i in range(120)]
    long_code = "```gdscript\n# This is a comment, NOT a markdown heading\nextends Node\n" + "\n".join(long_code_lines) + "\n```"
    md = f"""---
doc_id: godot-long-code
framework: godot
engine_version: "4.8"
source_url: https://docs.godotengine.org/example
---

# Shaders

Intro paragraph before the oversized code block.

## Big Example

{long_code}

Outro paragraph after the code block.
"""
    chunks = chunk_document(
        md,
        doc_id="fallback",
        source_url="https://fallback",
        framework="godot",
        engine_version="4.8",
        max_tokens=80,
    )
    code_chunks = [c for c in chunks if c.has_code]
    assert len(code_chunks) == 1
    assert code_chunks[0].content == long_code
    assert code_chunks[0].section_path == "Shaders > Big Example"
    assert code_chunks[0].doc_id == "godot-long-code"
    assert code_chunks[0].engine_version == "4.8"
    assert code_chunks[0].content.count("```") == 2


def test_markdown_chunker_handles_nested_backtick_fences():
    md = """# Docs

## Nested Example

````markdown
Example usage:
```python
print("hello")
```
````
"""
    chunks = chunk_document(
        md,
        doc_id="nested",
        source_url="https://example.com/nested",
        framework="fastapi",
        engine_version="0.115",
        max_tokens=40,
    )
    assert len(chunks) == 1
    assert chunks[0].has_code is True
    assert "```python" in chunks[0].content
    assert chunks[0].section_path == "Docs > Nested Example"


def test_html_chunker_preserves_pre_code_and_skips_nav():
    html = """<!doctype html>
<html>
<body>
  <nav>Ignored navigation link</nav>
  <main>
    <h1>Control Nodes</h1>
    <p>Use containers for responsive UI.</p>
    <h2>Box Flags</h2>
    <pre><code class="language-gdscript">var bar := ProgressBar.new()
bar.size_flags_horizontal = Control.SIZE_EXPAND_FILL</code></pre>
  </main>
  <footer>Ignored footer</footer>
</body>
</html>"""
    chunks = chunk_document(
        html,
        doc_id="ui-control",
        source_url="https://docs.godotengine.org/ui",
        framework="godot",
        engine_version="4.8",
        file_format="html",
        max_tokens=100,
    )
    joined = "\n".join(c.content for c in chunks)
    assert "Ignored navigation" not in joined
    assert "Ignored footer" not in joined
    code_chunks = [c for c in chunks if c.has_code]
    assert len(code_chunks) == 1
    assert code_chunks[0].section_path == "Control Nodes > Box Flags"
    assert "```gdscript" in code_chunks[0].content
    assert "size_flags_horizontal" in code_chunks[0].content


def test_build_fts_query_sanitizes_symbols():
    q = build_fts_query('What replaces @export and := in "Godot 4"?')
    assert q == '"what" OR "replaces" OR "export" OR "and" OR "in" OR "godot" OR "4"'


def test_reciprocal_rank_fusion_scoring():
    fused = reciprocal_rank_fusion([10, 20, 30], [20, 40, 10], k=60)
    scores = dict(fused)
    assert math.isclose(scores[10], 1 / 61 + 1 / 63)
    assert math.isclose(scores[20], 1 / 62 + 1 / 61)
    assert fused[0][0] == 20
    assert fused[1][0] == 10


def test_bm25_dense_hybrid_rerank_and_filters():
    conn = init_db(":memory:")
    samples = [
        ("gd-shader", "godot", "4.8", "Shading > Screen", "Use hint_screen_texture with SCREEN_UV.", 0),
        ("gd-move", "godot", "4.8", "Physics > 2D", "Call move_and_slide on CharacterBody2D.", 1),
        ("gd-old", "godot", "3.5", "Shading > Screen", "Use SCREEN_TEXTURE in Godot 3 shaders.", 0),
        ("fa-life", "fastapi", "0.115", "Events > Lifespan", "Use lifespan with asynccontextmanager.", 2),
        ("fa-sse", "fastapi", "0.115", "Streaming > SSE", "Use StreamingResponse for text/event-stream.", 3),
    ]
    for doc_id, fw, ver, sec, body, dim in samples:
        insert_chunk(
            conn,
            doc_id=doc_id,
            source_url=f"https://example.com/{doc_id}",
            framework=fw,
            engine_version=ver,
            section_path=sec,
            has_code=False,
            content=body,
            token_count=10,
            embedding=_basis_vec(dim),
        )

    # BM25 exact symbol + version filter
    bm25_hits = bm25_search(conn, "hint_screen_texture", framework="godot", engine_version="4.8", top_k=5)
    assert len(bm25_hits) == 1
    assert bm25_hits[0].doc_id == "gd-shader"

    # Dense search respects framework/version filter even when other frameworks share vector
    dense_hits = dense_search(conn, _basis_vec(0), framework="godot", engine_version="4.8", top_k=2)
    assert len(dense_hits) == 2
    assert all(c.framework == "godot" and c.engine_version == "4.8" for c in dense_hits)
    assert dense_hits[0].doc_id == "gd-shader"

    # Hybrid RRF mode
    hybrid_res = retrieve(
        conn,
        "hint_screen_texture shader",
        mode="hybrid",
        framework="godot",
        engine_version="4.8",
        top_k=2,
        embed_query=_make_fake_embedder,
    )
    assert hybrid_res.mode == "hybrid"
    assert hybrid_res.chunks[0].doc_id == "gd-shader"
    assert hybrid_res.retrieval_ms >= 0.0

    # hybrid_rerank mode invokes rerank_fn cleanly
    def _reverse_rerank(_query: str, cands: list[RetrievedChunk], k: int) -> list[RetrievedChunk]:
        return list(reversed(cands))[:k]

    rerank_res = retrieve(
        conn,
        "hint_screen_texture shader",
        mode="hybrid_rerank",
        framework="godot",
        engine_version="4.8",
        top_k=2,
        embed_query=_make_fake_embedder,
        rerank_fn=_reverse_rerank,
    )
    assert rerank_res.mode == "hybrid_rerank"
    assert len(rerank_res.chunks) == 2
    assert rerank_res.chunks[0].doc_id != hybrid_res.chunks[0].doc_id
    assert rerank_res.rerank_ms >= 0.0

    # Invalid mode rejected
    with pytest.raises(ValueError, match="Unsupported retrieval mode"):
        retrieve(conn, "test", mode="invalid_mode")

    conn.close()


def test_load_directory_is_idempotent(tmp_path: Path):
    conn = init_db(tmp_path / "test.db")
    raw_dir = Path("data/raw")
    embed_batch = lambda texts: [_make_fake_embedder(t) for t in texts]

    first = load_directory(raw_dir, conn=conn, embed_fn=embed_batch)
    stats_first = get_stats(conn)
    assert first["files"] >= 20
    assert first["chunks"] > first["files"]
    assert stats_first["chunks"] == stats_first["chunks_fts"] == stats_first["chunk_vectors"]

    second = load_directory(raw_dir, conn=conn, embed_fn=embed_batch)
    stats_second = get_stats(conn)
    assert second["chunks"] == first["chunks"]
    assert stats_second == stats_first
    conn.close()
