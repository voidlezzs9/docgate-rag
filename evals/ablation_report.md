# DocGate-RAG Retrieval Ablation Report

- **Corpus:** 400 docs / 3182 chunks (`data\docgate.db`)
- **Golden Set:** 60 queries (30 `exact_symbol`, 30 `conceptual`) (`evals\golden_set.jsonl`)
- **Settings:** RRF `k=60`, candidate pool `k=20`, eval `top_k=10`, `max_per_section=1`, warm ONNX embedder & FlashRank CPU reranker (`data/.flashrank_cache`)
- **Relevance:** Deduplicated exact match against verified `section_path` in `relevant_sections` (`framework` + `engine_version` filtered).

### Overall (60 queries)

| Mode | Recall@5 | MRR@3 | nDCG@10 | Substring@5 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.8750 | 0.6361 | 0.7340 | 0.9667 | 9.03 | 18.80 |
| `dense` | 0.8833 | 0.6417 | 0.7493 | 0.9333 | 24.27 | 27.65 |
| `hybrid` | 0.9083 | 0.6778 | 0.7618 | 0.9667 | 33.92 | 38.73 |
| `hybrid_rerank` | 0.8500 | 0.6500 | 0.7452 | 0.9500 | 249.58 | 309.39 |
| `gated_hybrid` | 0.9167 | 0.6583 | 0.7537 | 0.9667 | 105.47 | 274.49 |

### Exact Symbol (30 queries)

| Mode | Recall@5 | MRR@3 | nDCG@10 | Substring@5 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.8500 | 0.6500 | 0.7443 | 0.9333 | 9.45 | 21.48 |
| `dense` | 0.8333 | 0.6444 | 0.7334 | 0.8667 | 24.17 | 27.72 |
| `hybrid` | 0.8500 | 0.7111 | 0.7749 | 0.9333 | 34.05 | 38.98 |
| `hybrid_rerank` | 0.9000 | 0.6833 | 0.7676 | 0.9333 | 239.69 | 303.11 |
| `gated_hybrid` | 0.9000 | 0.6611 | 0.7468 | 0.9333 | 211.15 | 301.36 |

### Conceptual (30 queries)

| Mode | Recall@5 | MRR@3 | nDCG@10 | Substring@5 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.9000 | 0.6222 | 0.7237 | 1.0000 | 8.00 | 16.17 |
| `dense` | 0.9333 | 0.6389 | 0.7651 | 1.0000 | 24.92 | 27.58 |
| `hybrid` | 0.9667 | 0.6444 | 0.7488 | 1.0000 | 33.44 | 37.66 |
| `hybrid_rerank` | 0.8000 | 0.6167 | 0.7229 | 0.9667 | 253.61 | 312.69 |
| `gated_hybrid` | 0.9333 | 0.6556 | 0.7607 | 1.0000 | 61.00 | 260.81 |

## Top 5 Failure Cases (`gated_hybrid`)

1. **`bl-17`** (`conceptual`, `blender` `5.1`) — How can a Blender script run a callback repeatedly at a fixed time interval?
   - **Expected section(s):** `Application Timers (bpy.app.timers) > Run a Function n times every x seconds`
   - **Top 3 retrieved:** `Internal Data & Their Python Objects > Can I redraw during script execution?`, `Troubleshooting Errors & Crashes > Help! My script crashes Blender`, `Tips and Tricks > Use Blender without its User Interface`
   - **Metrics:** Recall@5=0.00, MRR@3=0.00, nDCG@10=0.00 (ranks -> bm25: None, dense: 7, hybrid: None, hybrid_rerank: None, gated_hybrid: None)
2. **`gd-08`** (`exact_symbol`, `godot` `4.8`) — Which PhysicsDirectSpaceState3D method casts a ray query in 3D space?
   - **Expected section(s):** `PhysicsDirectSpaceState3D > Method Descriptions`
   - **Top 3 retrieved:** `Ray-casting > Raycast query`, `Ray-casting > 3D ray casting from screen`, `Ray-casting > Accessing space`
   - **Metrics:** Recall@5=0.00, MRR@3=0.00, nDCG@10=0.30 (ranks -> bm25: 9, dense: 8, hybrid: 9, hybrid_rerank: 9, gated_hybrid: 9)
3. **`gd-02`** (`exact_symbol`, `godot` `4.8`) — Which shader hint replaces DEPTH_TEXTURE when reading depth in Godot 4 spatial shaders?
   - **Expected section(s):** `Advanced post-processing > Depth texture`
   - **Top 3 retrieved:** `Screen-reading shaders > Depth texture`, `Advanced post-processing > Example shader`, `Spatial shaders`
   - **Metrics:** Recall@5=0.00, MRR@3=0.00, nDCG@10=0.36 (ranks -> bm25: 3, dense: 3, hybrid: 2, hybrid_rerank: 6, gated_hybrid: 6)
4. **`fa-17`** (`conceptual`, `fastapi` `0.168`) — How can you limit concurrency of an expensive dependency shared across routes?
   - **Expected section(s):** `Advanced Dependencies > Limit dependency concurrency > Close the session before allowing another one`
   - **Top 3 retrieved:** `Advanced Dependencies > Limit dependency concurrency > Share the limit between routes`, `Advanced Dependencies > Limit dependency concurrency > Choose a limit for your application`, `Advanced Dependencies > Limit dependency concurrency > Dependencies that need more than one resource`
   - **Metrics:** Recall@5=0.00, MRR@3=0.00, nDCG@10=0.36 (ranks -> bm25: 3, dense: 5, hybrid: 3, hybrid_rerank: 6, gated_hybrid: 6)
5. **`gd-04`** (`exact_symbol`, `godot` `4.8`) — Which CharacterBody2D method moves the body using velocity and slides along collisions?
   - **Expected section(s):** `CharacterBody2D > Description`; `CharacterBody2D > Method Descriptions`
   - **Top 3 retrieved:** `Using CharacterBody2D/3D > Movement and collision`, `CharacterBody2D > Method Descriptions`, `Physics introduction > CharacterBody2D`
   - **Metrics:** Recall@5=0.50, MRR@3=0.50, nDCG@10=0.39 (ranks -> bm25: 1, dense: 5, hybrid: 2, hybrid_rerank: 2, gated_hybrid: 2)

## Where Reranking Helped vs. Hurt (`hybrid` → `hybrid_rerank`)

- **Helped:** 11 queries improved first-hit rank
- **Hurt:** 17 queries worsened first-hit rank

**Queries hurt by reranking (up to 5):**
- `gd-02` (`exact_symbol`): rank `2` → `6` — Which shader hint replaces DEPTH_TEXTURE when reading depth in Godot 4 spatial shaders?
- `gd-05` (`exact_symbol`): rank `1` → `3` — Which Area2D signal is emitted when a physics body enters its shape?
- `gd-11` (`conceptual`): rank `2` → `4` — When should you use an autoload singleton instead of regular nodes in a Godot scene tree?
- `gd-14` (`conceptual`): rank `1` → `3` — When should you pick AnimatedSprite2D, AnimationPlayer, or AnimationTree for animations?
- `gd-15` (`conceptual`): rank `1` → `2` — What is the tradeoff between loading a resource dynamically at runtime versus preloading it?

**Queries helped by reranking (up to 5):**
- `gd-01` (`exact_symbol`): rank `7` → `2` — Which shader hint replaces SCREEN_TEXTURE in Godot 4 canvas_item shaders?
- `gd-07` (`exact_symbol`): rank `2` → `1` — Which Tween method animates a property on a Node toward a target value over time?
- `gd-10` (`exact_symbol`): rank `None` → `4` — Which Resource flag ensures unique duplicates are created per scene instance?
- `gd-12` (`conceptual`): rank `4` → `1` — How does Godot handle running logic every frame versus fixed physics ticks versus input events?
- `gd-18` (`conceptual`): rank `3` → `2` — How can you prevent seams or gaps when configuring infinite repeating parallax scrolling in 2D?
