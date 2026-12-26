PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL,
    source_url TEXT NOT NULL,
    framework TEXT NOT NULL,         -- 'godot', 'blender', 'fastapi'
    engine_version TEXT NOT NULL,    -- '4.8', '5.1', '0.115'
    section_path TEXT NOT NULL,      -- 'ShaderMaterial > set_shader_parameter'
    has_code INTEGER NOT NULL DEFAULT 0,
    content TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_chunks_fw_ver
    ON chunks (framework, engine_version);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id
    ON chunks (doc_id);

-- BM25 full-text index synced with chunks
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    content,
    section_path,
    content='chunks',
    content_rowid='id',
    tokenize='porter unicode61'
);

-- Keep external-content FTS5 index automatically synchronized
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, content, section_path)
    VALUES (new.id, new.content, new.section_path);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content, section_path)
    VALUES ('delete', old.id, old.content, old.section_path);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content, section_path)
    VALUES ('delete', old.id, old.content, old.section_path);
    INSERT INTO chunks_fts(rowid, content, section_path)
    VALUES (new.id, new.content, new.section_path);
END;

-- 384-dim dense vectors (BAAI/bge-small-en-v1.5) via sqlite-vec
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_vectors USING vec0(
    chunk_id INTEGER PRIMARY KEY,
    embedding float[384]
);

-- Query telemetry for README cost/latency benchmarks
CREATE TABLE IF NOT EXISTS query_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT NOT NULL,
    query_type TEXT,                 -- 'exact_symbol' | 'multi_hop_synthesis'
    route_model TEXT NOT NULL,
    rerank_enabled INTEGER NOT NULL,
    cache_hit INTEGER NOT NULL DEFAULT 0,
    retrieval_ms REAL NOT NULL,
    rerank_ms REAL NOT NULL DEFAULT 0,
    ttft_ms REAL,
    input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    est_cost_usd REAL DEFAULT 0.0,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

-- Semantic response cache scoped by framework + engine_version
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
