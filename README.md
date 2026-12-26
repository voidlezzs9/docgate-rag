# DocGate-RAG

Version-pinned hybrid technical documentation RAG (SQLite FTS5 + `sqlite-vec` + gated CPU reranking) with semantic caching, inline `[chunk_id]` citations, OpenTelemetry tracing, and a deterministic CI regression gate.

> **Demo GIF:** `![DocGate-RAG 30s Demo](docs/demo.gif)` *(Run `uvicorn app.main:app` and open `http://127.0.0.1:8000` to record the 30-second demo GIF directly from `ui/demo.html`.)*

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

## Retrieval Ablation (Real Measured Results)

Evaluated across **400 official documentation pages / 3,182 chunks** and **60 verified queries** (`30 exact_symbol`, `30 conceptual`; zero invented paths) in [`evals/golden_set.jsonl`](evals/golden_set.jsonl). Settings: RRF `k=60`, candidate pool `k=20`, eval `top_k=10`, `max_per_section=1`, warm ONNX embedder (`BAAI/bge-small-en-v1.5`) and FlashRank CPU reranker (`ms-marco-TinyBERT-L-2-v2`, cached locally in `data/.flashrank_cache`).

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

Illustrative projection grounded in the actual token count measured by our live `/query` smoke test (`~1,083` input tokens / `~23` output tokens for concise exact lookups; `~1,800` input / `~180` output for synthesis) using the pricing table in [`app/router.py`](app/router.py):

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
- **Fixing Single-Label Eval Bias:** In the initial Phase 2 ablation, two of the top 5 "failures" were actually strict single-label evaluation bugs: for `fa-07` (`app.dependency_overrides`), retrieval surfaced the canonical page (`Testing Dependencies with Overrides > Use the app.dependency_overrides attribute`) at #1 while the label only listed `Settings and Environment Variables > Settings and testing`. For `gd-04` (`move_and_slide`), it surfaced `CharacterBody2D > Method Descriptions` at #2 while the label only listed `Description`. Adding section-level deduplication (`max_per_section=1`) and valid alternate section labels raised `hybrid` Recall@5 from `0.8667 → 0.9083` and `gated_hybrid` to **`0.9167`**.
- **What I'd Do Differently Next:**
  1. Benchmark a stronger cross-encoder (e.g., `ms-marco-MiniLM-L-12-v2` or BGE reranker) against `TinyBERT-L-2-v2` on `exact_symbol` **MRR@3**—notice `hybrid` still beats `gated_hybrid` on `exact_symbol` MRR@3 (`0.7111` vs `0.6611`).
  2. Tighten the query classifier with a small labeled set (several `bl-17` / `gd-02` misses came from borderline routing or generic query wording).
  3. Normalize `section_path` aliases in `golden_set.jsonl` with graded relevance (`0/1/2`) instead of binary labels, since 4 of the remaining 5 `gated_hybrid` failures (`gd-08`, `gd-02`, `fa-17`, `gd-04`) retrieved genuinely relevant sibling sections.
  4. Replace per-row Python cosine scans in `semantic_cache` with a dedicated `vec0` cache table once the cache exceeds ~10k entries.

---

## Quickstart

```powershell
# 1. Configure environment
cp .env.example .env  # add GEMINI_API_KEY (optional for offline retrieval smoke test)

# 2. Fetch official docs (400 pages) & build data/docgate.db (3,182 chunks)
.\.venv\Scripts\python.exe -m ingest.fetch_docs --clean
.\.venv\Scripts\python.exe -m ingest.load_corpus

# 3. Run 5-mode ablation & regenerate evals/baseline.json
.\.venv\Scripts\python.exe evals/ablation.py

# 4. Run full test suite (unit + API + CI regression gate + 10 prompt-injection tests)
.\.venv\Scripts\python.exe -m pytest -v

# 5. Start the API + Demo UI (http://127.0.0.1:8000)
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

### API Endpoints

- `GET /` — Single-file interactive Demo UI (`ui/demo.html`)
- `POST /query` — SSE streaming (`token`, `meta` with `citations`, `route_model`, `cache_hit`, `effective_mode`, latencies, `est_cost_usd`, and `done`)
- `GET /metrics` — Aggregated `p50`/`p95` latency, TTFT, cache hit rate, and `$/1k` queries from `query_logs`
- `GET /health` — Service status and SQLite table counts

### CI Regression Gate & Security Tests

[`.github/workflows/eval-gate.yml`](.github/workflows/eval-gate.yml) runs `pytest -v` on every push and pull request:
- Fails if `gated_hybrid` **Recall@5** or **MRR@3** drops more than **2%** below `evals/baseline.json`.
- Verifies **10 prompt-injection / indirect-jailbreak payloads** inside retrieved chunks are neutralized while preserving balanced `<context>` framing and `[chunk_id]` citations.
- Gates DeepEval faithfulness behind `RUN_LLM_EVALS=1` so PR CI stays zero-cost.
