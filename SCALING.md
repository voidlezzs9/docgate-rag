# Scaling DocGate-RAG Beyond Single-Node SQLite

DocGate-RAG intentionally uses a single SQLite file (`FTS5` + `sqlite-vec`) for the 400-page / 3,182-chunk documentation benchmark so anyone can reproduce the ablation and CI eval gate with zero external services. This note documents **where that design breaks** and the exact architecture swap for a multi-tenant production deployment.

## 1. Where the Current SQLite Architecture Breaks

| Component | Current Implementation | Where It Breaks |
| --- | --- | --- |
| **Vector Search** | `sqlite-vec` (`vec0` brute-force scan over 3,182 x 384-dim vectors) | Linear scan latency grows with corpus size; stays under ~25 ms at 3k chunks, but degrades past ~50k–100k chunks and cannot sustain concurrent high-QPS traffic. |
| **Write Concurrency** | Single-file SQLite (`query_logs`, `semantic_cache`, and ingestion writes share one DB file) | Single-writer lock limits throughput under multiple FastAPI replicas or live incremental doc updates. |
| **Semantic Cache** | Full scan over `semantic_cache` embeddings inside SQLite | Works fine for hundreds to a few thousand cached answers, but becomes a latency bottleneck past ~10k cache rows and is not shared across horizontal API pods. |
| **Ingestion** | Synchronous CLI batch scripts (`ingest/fetch_docs.py` + `ingest/load_corpus.py`) | Re-indexing 100k+ docs blocks on a single machine without retry queues, CDC, or content-hash incremental diffs. |
| **Multi-Tenant ACLs** | Scoped by `framework` and `engine_version` metadata | Enterprise workspaces require per-document `tenant_id` and `acl_groups` enforced *before* vector/BM25 top-k retrieval (never post-filtered). |

## 2. Target Production Stack (PostgreSQL + `pgvector` + Redis)

The retrieval contract in `retrieval/hybrid.py` (`bm25_search`, `dense_search`, `rrf_fuse`, `gated_hybrid`) is already decoupled from SQLite storage details. Scaling to 1M–10M+ chunks across multiple FastAPI replicas requires swapping three layers:

1. **Storage & Hybrid Retrieval -> PostgreSQL 16 + `pgvector` (HNSW) + `tsvector` (GIN):**
   - Replace `sqlite-vec` brute-force scans with an HNSW index (`vector_cosine_ops`) on `chunks.embedding`.
   - Replace FTS5 with a generated `tsvector` column + GIN index for lexical matching, fused in Python or SQL with the same Reciprocal Rank Fusion (`k = 60`) logic.
   - Enforce **permission-aware pre-filtering** directly in both SQL queries so unauthorized chunks are never retrieved or leaked via empty-context side channels:

```sql
-- Example permission-aware dense leg in PostgreSQL + pgvector
SELECT chunk_id, doc_id, section_path, content,
       1 - (embedding <=> $1::vector) AS cosine_sim
FROM chunks
WHERE tenant_id = $2
  AND acl_groups && $3::text[]
  AND ($4::text IS NULL OR framework = $4)
  AND ($5::text IS NULL OR engine_version = $5)
ORDER BY embedding <=> $1::vector
LIMIT 20;
```

   - Enable `pgvector` iterative index scans (`hnsw.iterative_scan = strict_order`) when selective tenant/ACL filters would otherwise shrink the HNSW candidate pool.

2. **Refusal-Safe Semantic Cache & Rate Limiting -> Redis (Stack / Vector Search):**
   - Move `semantic_cache` out of SQLite into a shared Redis cluster keyed by `(tenant_id, acl_hash, framework, engine_version, mode)` with a TTL (e.g., 24h) and automatic invalidation when a document's `content_hash` changes.
   - Keep the existing refusal-safe rule: never cache `"I do not have enough information..."` responses or error fallbacks.

3. **Incremental Ingestion -> Async Worker Queue (ARQ / Celery) + Content Hashing:**
   - Trigger ingestion on doc webhooks or scheduled crawls, hash each page/chunk (`SHA-256`), and only re-embed chunks whose hash changed.
   - Tombstone or delete removed chunks atomically so deleted documents disappear from both `tsvector` and `pgvector` indexes immediately.

4. **Telemetry & Eval Pipeline:**
   - Export the existing OpenTelemetry spans (`app/telemetry.py`) to an OTLP collector (Grafana Tempo, Honeycomb, or Arize Phoenix) instead of local SQLite `query_logs`.
   - Run nightly sampled trajectory/faithfulness checks on production traffic alongside the deterministic PR CI gate.
