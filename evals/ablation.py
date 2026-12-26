from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval.db import DEFAULT_DB_PATH, connect  # noqa: E402
from retrieval.hybrid import (  # noqa: E402
    RetrievedChunk,
    get_default_embed_fn,
    get_default_rerank_fn,
    retrieve,
)

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank", "gated_hybrid")


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def load_golden_set(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def match_relevant_section(chunk: RetrievedChunk, relevant_norm: set[str]) -> str | None:
    """Return the matched normalized relevant_section key for a chunk, if any."""
    sec_norm = _norm(chunk.section_path)
    if sec_norm in relevant_norm:
        return sec_norm
    doc_norm = _norm(chunk.doc_id)
    if doc_norm in relevant_norm:
        return doc_norm
    return None


def score_query(
    chunks: list[RetrievedChunk],
    relevant_sections: list[str],
    expected_substrings: list[str],
) -> dict[str, Any]:
    rel_norm_list = list(dict.fromkeys(_norm(s) for s in relevant_sections))
    rel_set = set(rel_norm_list)
    total_rel = len(rel_set)
    if total_rel == 0:
        return {
            "recall_5": 0.0,
            "mrr_3": 0.0,
            "ndcg_10": 0.0,
            "first_rank": None,
            "substring_hit_5": False,
        }

    # Recall@5 (unique relevant sections matched in top 5)
    matched_5: set[str] = set()
    for ch in chunks[:5]:
        hit = match_relevant_section(ch, rel_set)
        if hit:
            matched_5.add(hit)
    recall_5 = len(matched_5) / total_rel

    # MRR@3 (first relevant hit rank in top 3)
    mrr_3 = 0.0
    for rank, ch in enumerate(chunks[:3], start=1):
        if match_relevant_section(ch, rel_set):
            mrr_3 = 1.0 / rank
            break

    # nDCG@10 (deduplicated per distinct relevant section)
    seen_rel: set[str] = set()
    dcg_10 = 0.0
    first_rank: int | None = None
    for rank, ch in enumerate(chunks[:10], start=1):
        hit = match_relevant_section(ch, rel_set)
        if hit and hit not in seen_rel:
            seen_rel.add(hit)
            dcg_10 += 1.0 / math.log2(rank + 1)
            if first_rank is None:
                first_rank = rank
    ideal_count = min(total_rel, 10)
    idcg_10 = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_count + 1))
    ndcg_10 = (dcg_10 / idcg_10) if idcg_10 > 0 else 0.0

    # Expected substring hit check across top 5 retrieved chunks
    top5_text = "\n".join(f"{c.section_path}\n{c.content}" for c in chunks[:5]).lower()
    substring_hit_5 = all(s.lower() in top5_text for s in expected_substrings) if expected_substrings else True

    return {
        "recall_5": recall_5,
        "mrr_3": mrr_3,
        "ndcg_10": ndcg_10,
        "first_rank": first_rank,
        "substring_hit_5": substring_hit_5,
    }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def summarize(records: list[dict[str, Any]]) -> dict[str, float]:
    latencies = [r["total_ms"] for r in records]
    return {
        "n": len(records),
        "recall_5": statistics.fmean(r["recall_5"] for r in records) if records else 0.0,
        "mrr_3": statistics.fmean(r["mrr_3"] for r in records) if records else 0.0,
        "ndcg_10": statistics.fmean(r["ndcg_10"] for r in records) if records else 0.0,
        "sub_hit_5": statistics.fmean(1.0 if r["substring_hit_5"] else 0.0 for r in records) if records else 0.0,
        "p50_ms": percentile(latencies, 50),
        "p95_ms": percentile(latencies, 95),
    }


def format_table(title: str, mode_stats: dict[str, dict[str, float]]) -> str:
    lines = [
        f"### {title}",
        "",
        "| Mode | Recall@5 | MRR@3 | nDCG@10 | Substring@5 | p50 (ms) | p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode in MODES:
        s = mode_stats[mode]
        lines.append(
            f"| `{mode}` | {s['recall_5']:.4f} | {s['mrr_3']:.4f} | {s['ndcg_10']:.4f} "
            f"| {s['sub_hit_5']:.4f} | {s['p50_ms']:.2f} | {s['p95_ms']:.2f} |"
        )
    return "\n".join(lines)


def _format_failure_section(
    all_results: dict[str, list[dict[str, Any]]],
    primary_mode: str = "gated_hybrid",
) -> list[str]:
    primary = all_results[primary_mode]
    by_id_mode = {
        mode: {r["id"]: r for r in records}
        for mode, records in all_results.items()
    }

    # Worst failures first: lowest Recall@5, then MRR@3, then nDCG@10
    failures = sorted(
        [r for r in primary if r["recall_5"] < 1.0 or r["mrr_3"] < 1.0],
        key=lambda r: (r["recall_5"], r["mrr_3"], r["ndcg_10"]),
    )[:5]

    lines = [f"## Top 5 Failure Cases (`{primary_mode}`)", ""]
    if not failures:
        lines.append(f"No failures observed across the golden set for `{primary_mode}`.")
        return lines

    for idx, rec in enumerate(failures, start=1):
        qid = rec["id"]
        bm = by_id_mode["bm25"][qid]
        dn = by_id_mode["dense"][qid]
        hyb = by_id_mode["hybrid"][qid]
        hr = by_id_mode["hybrid_rerank"][qid]
        expected = "; ".join(f"`{s}`" for s in rec["relevant_sections"])
        top_got = ", ".join(f"`{s}`" for s in rec["top3_sections"]) or "*(none)*"
        diag = (
            f"ranks -> bm25: {bm['first_rank']}, dense: {dn['first_rank']}, "
            f"hybrid: {hyb['first_rank']}, hybrid_rerank: {hr['first_rank']}, "
            f"gated_hybrid: {rec['first_rank']}"
        )
        lines.append(
            f"{idx}. **`{qid}`** (`{rec['type']}`, `{rec['framework']}` `{rec['version']}`) — {rec['query']}\n"
            f"   - **Expected section(s):** {expected}\n"
            f"   - **Top 3 retrieved:** {top_got}\n"
            f"   - **Metrics:** Recall@5={rec['recall_5']:.2f}, MRR@3={rec['mrr_3']:.2f}, nDCG@10={rec['ndcg_10']:.2f} ({diag})"
        )
    return lines


def _format_rerank_delta(all_results: dict[str, list[dict[str, Any]]]) -> list[str]:
    hyb_by_id = {r["id"]: r for r in all_results["hybrid"]}
    rer_by_id = {r["id"]: r for r in all_results["hybrid_rerank"]}
    helped: list[tuple[str, str, int | None, int | None, str]] = []
    hurt: list[tuple[str, str, int | None, int | None, str]] = []

    for qid, h in hyb_by_id.items():
        r = rer_by_id[qid]
        h_rank = h["first_rank"] if h["first_rank"] is not None else 99
        r_rank = r["first_rank"] if r["first_rank"] is not None else 99
        if r_rank < h_rank:
            helped.append((qid, r["type"], h["first_rank"], r["first_rank"], r["query"]))
        elif r_rank > h_rank:
            hurt.append((qid, r["type"], h["first_rank"], r["first_rank"], r["query"]))

    lines = [
        "## Where Reranking Helped vs. Hurt (`hybrid` → `hybrid_rerank`)",
        "",
        f"- **Helped:** {len(helped)} queries improved first-hit rank",
        f"- **Hurt:** {len(hurt)} queries worsened first-hit rank",
        "",
    ]
    if hurt:
        lines.append("**Queries hurt by reranking (up to 5):**")
        for qid, qtype, hr, rr, query in hurt[:5]:
            lines.append(f"- `{qid}` (`{qtype}`): rank `{hr}` → `{rr}` — {query}")
        lines.append("")
    if helped:
        lines.append("**Queries helped by reranking (up to 5):**")
        for qid, qtype, hr, rr, query in helped[:5]:
            lines.append(f"- `{qid}` (`{qtype}`): rank `{hr}` → `{rr}` — {query}")
    return lines


def run_ablation(
    *,
    golden_path: Path,
    db_path: Path,
    out_path: Path,
    baseline_path: Path | None = Path("evals/baseline.json"),
    rrf_k: int = 60,
    candidate_k: int = 20,
    eval_top_k: int = 10,
    max_per_section: int = 1,
) -> str:
    rows = load_golden_set(golden_path)
    conn = connect(db_path)

    embed_fn = get_default_embed_fn()
    rerank_fn = get_default_rerank_fn()

    # Warm up both ONNX models before timing so p50/p95 reflect steady-state latency.
    warmup_query = rows[0]["query"] if rows else "warmup query"
    _ = retrieve(
        conn,
        warmup_query,
        mode="hybrid_rerank",
        top_k=eval_top_k,
        candidate_k=candidate_k,
        rrf_k=rrf_k,
        embed_query=embed_fn,
        rerank_fn=rerank_fn,
    )

    all_results: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for mode in MODES:
        t_mode = time.perf_counter()
        for row in rows:
            res = retrieve(
                conn,
                row["query"],
                mode=mode,
                framework=row.get("framework"),
                engine_version=row.get("version"),
                top_k=eval_top_k,
                candidate_k=candidate_k,
                rrf_k=rrf_k,
                max_per_section=max_per_section,
                embed_query=embed_fn,
                rerank_fn=rerank_fn,
            )
            scored = score_query(
                res.chunks,
                row["relevant_sections"],
                row.get("expected_substrings", []),
            )
            all_results[mode].append(
                {
                    "id": row["id"],
                    "type": row["type"],
                    "framework": row["framework"],
                    "version": row["version"],
                    "query": row["query"],
                    "relevant_sections": row["relevant_sections"],
                    "top3_sections": [c.section_path for c in res.chunks[:3]],
                    "retrieval_ms": res.retrieval_ms,
                    "rerank_ms": res.rerank_ms,
                    "total_ms": round(res.retrieval_ms + res.rerank_ms, 2),
                    **scored,
                }
            )
        elapsed = time.perf_counter() - t_mode
        print(f"Completed mode={mode} ({len(rows)} queries) in {elapsed:.2f}s", flush=True)

    chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    doc_count = conn.execute("SELECT COUNT(DISTINCT doc_id) FROM chunks").fetchone()[0]
    conn.close()

    overall_stats = {m: summarize(all_results[m]) for m in MODES}
    exact_stats = {m: summarize([r for r in all_results[m] if r["type"] == "exact_symbol"]) for m in MODES}
    concept_stats = {m: summarize([r for r in all_results[m] if r["type"] == "conceptual"]) for m in MODES}

    n_all = len(rows)
    n_exact = sum(1 for r in rows if r["type"] == "exact_symbol")
    n_concept = sum(1 for r in rows if r["type"] == "conceptual")

    report_parts = [
        "# DocGate-RAG Retrieval Ablation Report",
        "",
        f"- **Corpus:** {doc_count} docs / {chunk_count} chunks (`{db_path}`)",
        f"- **Golden Set:** {n_all} queries ({n_exact} `exact_symbol`, {n_concept} `conceptual`) (`{golden_path}`)",
        f"- **Settings:** RRF `k={rrf_k}`, candidate pool `k={candidate_k}`, eval `top_k={eval_top_k}`, `max_per_section={max_per_section}`, warm ONNX embedder & FlashRank CPU reranker (`data/.flashrank_cache`)",
        "- **Relevance:** Deduplicated exact match against verified `section_path` in `relevant_sections` (`framework` + `engine_version` filtered).",
        "",
        format_table(f"Overall ({n_all} queries)", overall_stats),
        "",
        format_table(f"Exact Symbol ({n_exact} queries)", exact_stats),
        "",
        format_table(f"Conceptual ({n_concept} queries)", concept_stats),
        "",
        "\n".join(_format_failure_section(all_results, primary_mode="gated_hybrid")),
        "",
        "\n".join(_format_rerank_delta(all_results)),
        "",
    ]
    report = "\n".join(report_parts)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")

    if baseline_path is not None:
        baseline_payload = {
            "docs": doc_count,
            "chunks": chunk_count,
            "golden_queries": n_all,
            "settings": {
                "rrf_k": rrf_k,
                "candidate_k": candidate_k,
                "eval_top_k": eval_top_k,
                "max_per_section": max_per_section,
            },
            "overall": overall_stats,
            "exact_symbol": exact_stats,
            "conceptual": concept_stats,
        }
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps(baseline_payload, indent=2) + "\n", encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-mode retrieval ablation on DocGate-RAG.")
    parser.add_argument("--golden", default="evals/golden_set.jsonl")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--out", default="evals/ablation_report.md")
    parser.add_argument("--baseline", default="evals/baseline.json")
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-per-section", type=int, default=1)
    args = parser.parse_args()

    report = run_ablation(
        golden_path=Path(args.golden),
        db_path=Path(args.db),
        out_path=Path(args.out),
        baseline_path=Path(args.baseline) if args.baseline else None,
        rrf_k=args.rrf_k,
        candidate_k=args.candidate_k,
        eval_top_k=args.top_k,
        max_per_section=args.max_per_section,
    )
    print("\n" + report)


if __name__ == "__main__":
    main()
