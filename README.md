<div align="center">

# DocGate-RAG

**Version-pinned hybrid technical documentation RAG with SQLite FTS5 + `sqlite-vec`, gated CPU reranking, semantic caching, inline `[chunk_id]` citations, and a CI eval gate.**

[![Eval Gate CI](https://github.com/voidlezzs9/docgate-rag/actions/workflows/eval-gate.yml/badge.svg)](https://github.com/voidlezzs9/docgate-rag/actions/workflows/eval-gate.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-FTS5%20%2B%20sqlite--vec-003B57?logo=sqlite&logoColor=white)
![Recall@5](https://img.shields.io/badge/Recall%405-0.9167-22c55e)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Live Demo:** [docgate-rag.onrender.com](https://docgate-rag.onrender.com/) *(Render free tier — first request may take ~50s to wake from sleep)*

<br />

<img src="docs/demo.gif" alt="DocGate-RAG live SSE demo" width="840" />

<sub>Cropped from the live UI (`ui/demo.html`) querying Godot 4.8, Blender 5.1, and FastAPI 0.168 · <a href="docs/demo.mp4">Full HD MP4</a></sub>

</div>

---

## Why DocGate-RAG?

| Highlight | What It Does |
| --- | --- |
| **Local-First + Dockerized** | One SQLite DB (`data/docgate.db`) stores **3,182 chunks** from **400 official doc pages** (FTS5 BM25 + 384-dim `sqlite-vec` embeddings). Boots in one command via `docker compose up --build`; see [`SCALING.md`](SCALING.md) for the PostgreSQL + `pgvector` + Redis scaling path. |
| **Measured 5-Mode Ablation** | Benchmarks `bm25`, `dense`, `hybrid` (`RRF k=60`), `hybrid_rerank`, and `gated_hybrid` across **60 verified queries** (`30 exact_symbol` / `30 conceptual`). |
| **Gated CPU Reranking** | Reranking helped `exact_symbol` Recall@5 (**+5 pts**) but hurt `conceptual` (**−17 pts**) and added **~215 ms** p50. Running FlashRank only on `exact_symbol` queries reaches **~92% Recall@5** (`0.9167`) while cutting p50 latency by **58%** (`~250 ms` → `~105 ms`). |
| **CI Regression & Security Gate** | GitHub Actions caches the corpus + index, fails PRs if `Recall@5` or `MRR@3` drops **>2%** below `evals/baseline.json`, runs **10 prompt-injection tests**, and verifies the Docker build. |

---

## Architecture

```mermaid
flowchart LR
    A["Official Docs (400 pages)\nGodot 4.8 · Blender 5.1 · FastAPI 0.168"] --> B["Code-Safe Chunker\ningest/chunker.py"]
    B --> C["SQLite Dual Index (3,182 chunks)\nFTS5 BM25 + sqlite-vec float[384]"]
    Q["POST /query"] --> D["Query Embedder\nBAAI/bge-small-en-v1.5 (ONNX)"]
    D --> E{"Semantic Cache\ncosine >= 0.94\n(fw + version scoped)"}
    E -- "HIT" --> SSE["SSE Stream\ntoken + citations + meta"]
    E -- "MISS" --> F["gated_hybrid Retrieval\nRRF k=60 + section dedup"]
    C --> F
    F -- "exact_symbol" --> R["FlashRank CPU Reranker\nTinyBERT-L-2-v2"]
    F -- "conceptual" --> G["Skip Rerank\n(faster + higher recall)"]
    R --> H["Sanitized Grounded Prompt\n[chunk_id] + injection defense"]
    G --> H
    H --> I["Complexity Router\nFAST_MODEL vs STRONG_MODEL"]
    I --> J["Gemini Stream\ngoogle-genai"]
    J --> E
    J --> SSE
    SSE --> K["query_logs (SQLite)\n+ OpenTelemetry / Arize Phoenix"]
```

---

## Retrieval Ablation (Measured Results)

Evaluated across **400 official documentation pages / 3,182 chunks** and **60 verified queries** (`30 exact_symbol`, `30 conceptual`) in [`evals/golden_set.jsonl`](evals/golden_set.jsonl). Settings: RRF `k=60`, candidate pool `k=20`, eval `top_k=10`, `max_per_section=1`, warm ONNX embedder (`BAAI/bge-small-en-v1.5`) and FlashRank CPU reranker (`ms-marco-TinyBERT-L-2-v2`, cached locally in `data/.flashrank_cache`).

Full report: [`evals/ablation_report.md`](evals/ablation_report.md) · CI baseline: [`evals/baseline.json`](evals/baseline.json)

### Overall (60 queries)

| Mode | Recall@5 | MRR@3 | nDCG@10 | Substring@5 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.8750 | 0.6361 | 0.7340 | 0.9667 | 9.03 | 18.80 |
| `dense` | 0.8833 | 0.6417 | 0.7493 | 0.9333 | 24.27 | 27.65 |
| `hybrid` | 0.9083 | **0.6778** | **0.7618** | 0.9667 | 33.92 | 38.73 |
| `hybrid_rerank` | 0.8500 | 0.6500 | 0.7452 | 0.9500 | 249.58 | 309.39 |
| **`gated_hybrid`** *(default)* | **0.9167** | 0.6583 | 0.7537 | 0.9667 | 105.47 | 274.49 |

### Exact Symbol (30 queries)

| Mode | Recall@5 | MRR@3 | nDCG@10 | Substring@5 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.8500 | 0.6500 | 0.7443 | 0.9333 | 9.45 | 21.48 |
| `dense` | 0.8333 | 0.6444 | 0.7334 | 0.8667 | 24.17 | 27.72 |
| `hybrid` | 0.8500 | **0.7111** | **0.7749** | 0.9333 | 34.05 | 38.98 |
| `hybrid_rerank` | **0.9000** | 0.6833 | 0.7676 | 0.9333 | 239.69 | 303.11 |
| **`gated_hybrid`** | **0.9000** | 0.6611 | 0.7468 | 0.9333 | 211.15 | 301.36 |

### Conceptual (30 queries)

| Mode | Recall@5 | MRR@3 | nDCG@10 | Substring@5 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.9000 | 0.6222 | 0.7237 | 1.0000 | 8.00 | 16.17 |
| `dense` | 0.9333 | 0.6389 | **0.7651** | 1.0000 | 24.92 | 27.58 |
| `hybrid` | **0.9667** | 0.6444 | 0.7488 | 1.0000 | 33.44 | 37.66 |
| `hybrid_rerank` | 0.8000 | 0.6167 | 0.7229 | 0.9667 | 253.61 | 312.69 |
| **`gated_hybrid`** | 0.9333 | **0.6556** | 0.7607 | **1.0000** | 61.00 | 260.81 |

---

## Cost & Latency Summary ($ / 1k Queries)

Illustrative projection grounded in the token counts measured by the live `/query` stream (`~1,083` input / `~23` output tokens for concise exact lookups; `~1,800` input / `~180` output for synthesis) using the pricing table in [`app/router.py`](app/router.py):

| Configuration | Assumed Model Mix | Cache Hit Rate | Avg. Est. $/1k Queries | Retrieval p50 (ms) |
| --- | --- | ---: | ---: | ---: |
| Always-strong baseline (`hybrid_rerank`, no cache) | 100% `gemini-2.5-pro` ($1.25/$10.00 per 1M) | 0% | ~$2.82 | 249.58 |
| Routed (`gated_hybrid`, no cache) | 50% `gemini-4-neon` ($0.30/$1.20) · 50% `gemini-2.5-pro` | 0% | ~$2.20 | 105.47 |
| **Routed + Semantic Cache (`gated_hybrid`, `>=0.94`)** | 50% `gemini-4-neon` · 50% `gemini-2.5-pro` | 30% | **~$1.54** | **~74 ms** |
| All-fast (`gated_hybrid` + cache, `gemini-4-neon`) | 100% `gemini-4-neon` ($0.30/$1.20 per 1M) | 30% | **~$0.39** | **~74 ms** |

*(Actual live per-request totals, `p50`/`p95` latency, TTFT, cache hit rate, and `est_cost_per_1k_usd` are exposed at `GET /metrics` from SQLite `query_logs`.)*

---

## Where Reranking Hurt, Fixing Single-Label Eval Bias & What I'd Do Differently

- **Where Reranking Hurt:** Running FlashRank's default `ms-marco-TinyBERT-L-2-v2` cross-encoder unconditionally (`hybrid_rerank`) improved **`exact_symbol` Recall@5 (`0.8500 → 0.9000`)**, but dropped **`conceptual` Recall@5 sharply (`0.9667 → 0.8000`)** and worsened **17 queries** vs. helping **11**—while adding **+215 ms p50 latency** (`33.92 ms → 249.58 ms`). Gating reranking behind `exact_symbol` (`gated_hybrid`) raised overall Recall@5 to **0.9167**, kept conceptual Substring@5 at **1.0000**, and cut overall p50 latency by **58%** (`249.58 ms → 105.47 ms`).
- **Fixing Single-Label Eval Bias:** In the initial Phase 2 ablation, two of the top 5 "failures" were strict single-label evaluation bugs: for `fa-07` (`app.dependency_overrides`), retrieval surfaced the canonical page (`Testing Dependencies with Overrides > Use the app.dependency_overrides attribute`) at #1 while the label only listed `Settings and Environment Variables > Settings and testing`. For `gd-04` (`move_and_slide`), it surfaced `CharacterBody2D > Method Descriptions` at #2 while the label only listed `Description`. Adding section-level deduplication (`max_per_section=1`) and valid alternate section labels raised `hybrid` Recall@5 from `0.8667 → 0.9083` and `gated_hybrid` to **`0.9167`**.
- **Known Limitations & Scaling Path:**
  - **Corpus scale:** `sqlite-vec` runs brute-force vector scans. It stays under ~25 ms at 3,182 chunks, but slows down past ~50k–100k chunks.
  - **Concurrency & multi-tenancy:** Single-file SQLite isn't suited for multiple horizontally scaled API pods or enterprise per-user ACLs. See [`SCALING.md`](SCALING.md) for the exact swap to PostgreSQL (`pgvector` HNSW + `tsvector` with SQL ACL pre-filtering) and Redis.
  - **Reranker trade-off:** `hybrid` still edges `gated_hybrid` on `exact_symbol` MRR@3 (`0.7111` vs `0.6611`); a stronger cross-encoder (`MiniLM-L-12-v2` or BGE) is the next experiment.
  - **Eval set size:** 60 verified queries catch regressions cleanly in CI, but production use would need graded relevance (`0/1/2`) and nightly sampled traffic evals.

---

## Project Layout

```text
DocGate-RAG/
├── app/
│   ├── main.py              # FastAPI app: GET /, POST /query (SSE), GET /metrics, GET /health
│   ├── router.py            # Query classifier, prompt-injection sanitizer, Gemini streamer, cost estimator
│   └── telemetry.py         # OpenTelemetry spans (OTLP / Arize Phoenix) + SQLite query_logs aggregation
├── ingest/
│   ├── chunker.py           # Code-block-preserving Markdown & HTML chunker
│   ├── fetch_docs.py        # Async fetcher for Godot 4.8, Blender 5.1, and FastAPI 0.168 docs
│   └── load_corpus.py       # Idempotent batch embedder (fastembed) -> FTS5 + vec0
├── retrieval/
│   ├── schema.sql           # SQLite schema with FTS5 sync triggers & semantic_cache table
│   ├── db.py                # sqlite-vec connection helper & vector serialization
│   ├── hybrid.py            # bm25, dense, hybrid (RRF k=60), hybrid_rerank, gated_hybrid + section dedup
│   └── cache.py             # Version-scoped semantic response cache
├── evals/
│   ├── golden_set.jsonl     # 60 verified queries (30 exact_symbol / 30 conceptual)
│   ├── ablation.py          # 5-mode ablation runner producing Markdown report + baseline.json
│   ├── ablation_report.md   # Latest measured benchmark & top failure cases
│   ├── baseline.json        # Committed CI regression thresholds
│   └── test_gate.py         # Recall@5/MRR@3 gate + 10 prompt-injection tests + optional DeepEval
├── tests/
│   ├── test_phase1.py       # Schema, chunking, FTS5, vec0, RRF, and idempotent ingest tests
│   └── test_api.py          # SSE framing, citations, semantic cache scope isolation, /metrics tests
├── ui/
│   └── demo.html            # Single-file interactive SSE demo UI served at GET /
├── docs/
│   ├── demo.gif             # Inline README demo animation
│   ├── demo-screenshot.png  # Static UI preview
│   └── demo.mp4             # Full HD screen recording
├── .github/workflows/
│   └── eval-gate.yml        # Cached corpus build + pytest regression gate + Docker build check
├── Dockerfile               # Non-root container image (pre-builds SQLite index at build time)
├── docker-compose.yml       # One-command local startup
├── render.yaml              # Render Blueprint for live demo deployment
├── SCALING.md               # SQLite -> PostgreSQL + pgvector + Redis migration guide
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

<details>
<summary><strong>Static UI Preview</strong></summary>
<br />
<img src="docs/demo-screenshot.png" alt="DocGate-RAG static screenshot" width="840" />
</details>

---

## Quickstart

### Option A: Docker (One Command)

```bash
# Optional: export GEMINI_API_KEY=... for live LLM synthesis (runs in retrieval + citation mode without a key)
docker compose up --build
# Serves the API and Demo UI on port 8000
```

### Option B: Local Python

```powershell
# 1. Configure environment (GEMINI_API_KEY optional for offline retrieval smoke test)
cp .env.example .env

# 2. Install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Fetch official docs (400 pages) & build data/docgate.db (3,182 chunks)
python -m ingest.fetch_docs --clean
python -m ingest.load_corpus

# 4. Run 5-mode ablation & regenerate evals/baseline.json
python evals/ablation.py

# 5. Run full test suite (unit + API + CI regression gate + 10 prompt-injection tests)
pytest -v

# 6. Start the API + Demo UI (http://127.0.0.1:8000)
uvicorn app.main:app --reload
```

### API Endpoints

| Endpoint | Description |
| --- | --- |
| `GET /` | Single-file interactive Demo UI (`ui/demo.html`) |
| `POST /query` | SSE streaming (`token`, `meta` with `citations`, `route_model`, `cache_hit`, `effective_mode`, latencies, `est_cost_usd`, and `done`) |
| `GET /metrics` | Aggregated `p50`/`p95` latency, TTFT, cache hit rate, and `$/1k` queries from `query_logs` |
| `GET /health` | Service status and SQLite table counts |

---

## License

[MIT](LICENSE) © 2026 Voidlezzs9
