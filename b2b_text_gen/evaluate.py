"""Evaluation: ablation study comparing filter-then-search vs pure semantic search.

Proves that self-querying decomposition (metadata pre-filter + cosine similarity)
outperforms searching the full corpus without filters.

Pipeline:
  Phase 2: run_retrieval() — same HyDE embedding, two configs (A: no filter, B: filter)
  Phase 3: judging happens in Claude Code (human-in-the-loop, 0-3 graded relevance)
  Phase 4: compute_and_report() — load judgments, compute P@K, nDCG, MRR, generate report

Usage:
  python -m b2b_text_gen.evaluate run              # Phase 2: retrieval
  python -m b2b_text_gen.evaluate report --run 001  # Phase 4: metrics + report

References:
    - QAM: arXiv:2508.04683 — query decomposition improves retrieval
    - Two-Step RAG: IEEE Latin America Transactions — 1.94x quality improvement
    - RAGAS: arXiv:2309.15217 — RAG evaluation framework

Data source: ZEFIX — Federal Commercial Registry Office (FCRO).
Open use, must provide the source.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from b2b_text_gen.collect import strip_uid
from b2b_text_gen.interview import generate_hyde
from b2b_text_gen.search import SearchResponse, search

load_dotenv()

# ─── Config ──────────────────────────────────────────────────────────────────

PROJECT_DIR = Path(__file__).parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
EVAL_DIR = PROJECT_DIR / "data" / "eval"
REPORTS_DIR = PROJECT_DIR / "experiments" / "reports"

QUERY_SET_PATH = EVAL_DIR / "query_set.json"

TOP_K = 10
K_VALUES = [5, 10]
RELEVANCE_THRESHOLD = 2  # score >= 2 counts as "relevant" for P/R/F1/MRR

# LLM for HyDE generation (reused from interview.py via generate_hyde)
LLM_BASE_URL = os.getenv("CSCS_BASE_URL", "https://api.swissai.svc.cscs.ch/v1/")
LLM_API_KEY = os.getenv("CSCS_API_KEY", "")


# ─── Data Loading ────────────────────────────────────────────────────────────


def _load_company(uid: str) -> dict | None:
    """Load a single company JSON from data/raw/.

    Args:
        uid: Company UID (any format).

    Returns:
        Parsed JSON dict, or None if not found.
    """
    stripped = strip_uid(uid)
    path = RAW_DIR / f"{stripped}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _load_query_set(path: Path | None = None) -> list[dict]:
    """Load the fixed evaluation query set.

    Args:
        path: Path to query_set.json (defaults to QUERY_SET_PATH).

    Returns:
        List of query dicts with id, center_uid, query_type, etc.
    """
    p = path or QUERY_SET_PATH
    with open(p) as f:
        return json.load(f)


def _next_run_id() -> str:
    """Get the next run ID from existing files in data/eval/."""
    existing = list(EVAL_DIR.glob("run_*.json"))
    if not existing:
        return "001"
    nums = []
    for p in existing:
        try:
            num_str = p.stem.split("_")[1]
            nums.append(int(num_str))
        except (IndexError, ValueError):
            pass
    next_num = max(nums, default=0) + 1
    return f"{next_num:03d}"


# ─── Phase 2: Retrieval Run ─────────────────────────────────────────────────


def _run_single_query(query: dict) -> dict:
    """Run one query through both configs: no-filter (A) and filter (B).

    Steps:
    1. Load center company from raw data
    2. Build intent_result dict for generate_hyde()
    3. Generate HyDE embedding (one embedding, used for both configs)
    4. Config A: search full corpus (metadata_filters=None)
    5. Config B: search with metadata pre-filter

    Args:
        query: One entry from query_set.json.

    Returns:
        Round result dict with both configs' search results.
    """
    query_id = query["id"]
    uid = query["center_uid"]
    print(f"\n  [{query_id}] {query['center_name']} — {query['query_type']}")

    # Load center company
    company = _load_company(uid)
    if company is None:
        print(f"    SKIP: company {uid} not found")
        return {"query_id": query_id, "skipped": True, "reason": "company not found"}

    # Build intent_result for generate_hyde() — same structure as discover_intent()
    intent_result = {
        "decomposed": {
            "query_type": query["query_type"],
            "semantic_query": query["semantic_query"],
            "metadata_filters": query.get("metadata_filters", {}),
        }
    }

    # Generate HyDE — one embedding shared by both configs
    print(f"    Query: {query['semantic_query'][:80]}...")
    hyde_result = generate_hyde(intent_result, company)
    hyde_embedding = hyde_result["hyde_embedding"]
    hyde_text = hyde_result["hyde_text"]
    metadata_filters = query.get("metadata_filters", {})

    # Config A: baseline — search full corpus, no metadata filter
    resp_a = search(
        hyde_embedding=hyde_embedding,
        metadata_filters=None,
        query_type=query["query_type"],
        hyde_text=hyde_text,
        exclude_uid=uid,
        top_k=TOP_K,
    )

    # Config B: filter-then-search — metadata pre-filter first
    resp_b = search(
        hyde_embedding=hyde_embedding,
        metadata_filters=metadata_filters,
        query_type=query["query_type"],
        hyde_text=hyde_text,
        exclude_uid=uid,
        top_k=TOP_K,
    )

    print(f"    Config A: {resp_a.n_candidates} candidates → top {len(resp_a.results)}")
    print(f"    Config B: {resp_b.n_candidates} candidates → top {len(resp_b.results)}")
    if resp_b.filters_relaxed:
        for w in resp_b.filters_relaxed:
            print(f"    [RELAXED] {w}")

    def _serialize_results(resp: SearchResponse) -> list[dict]:
        return [
            {
                "rank": r.rank,
                "uid": r.uid,
                "name": r.name,
                "score": round(r.score, 4),
                "supply_text": r.supply_text,
                "metadata": r.metadata,
            }
            for r in resp.results
        ]

    return {
        "query_id": query_id,
        "center_uid": uid,
        "center_name": query["center_name"],
        "query_type": query["query_type"],
        "semantic_query": query["semantic_query"],
        "metadata_filters": metadata_filters,
        "hyde_text": hyde_text,
        "skipped": False,
        "config_a": {
            "name": "baseline_no_filter",
            "n_candidates": resp_a.n_candidates,
            "results": _serialize_results(resp_a),
        },
        "config_b": {
            "name": "filter_then_search",
            "n_candidates": resp_b.n_candidates,
            "metadata_filters_applied": resp_b.filters_applied,
            "filters_relaxed": resp_b.filters_relaxed,
            "results": _serialize_results(resp_b),
        },
    }


def run_retrieval(query_set_path: str | None = None) -> dict:
    """Phase 2: Run all queries through both configs, save results.

    Args:
        query_set_path: Optional override for query set file.

    Returns:
        Full run result dict (also saved to data/eval/run_{id}.json).
    """
    queries = _load_query_set(Path(query_set_path) if query_set_path else None)
    run_id = _next_run_id()

    print(f"{'=' * 60}")
    print(f"  Evaluation Run {run_id} — {len(queries)} queries")
    print(f"{'=' * 60}")

    start_time = time.time()
    rounds: list[dict] = []

    for query in queries:
        result = _run_single_query(query)
        rounds.append(result)

    elapsed = time.time() - start_time
    valid_rounds = [r for r in rounds if not r.get("skipped")]

    run_result = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query_set": str(QUERY_SET_PATH),
        "n_queries": len(queries),
        "n_valid": len(valid_rounds),
        "elapsed_seconds": round(elapsed, 1),
        "top_k": TOP_K,
        "rounds": rounds,
    }

    # Save run
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    run_path = EVAL_DIR / f"run_{run_id}.json"
    with open(run_path, "w") as f:
        json.dump(run_result, f, ensure_ascii=False, indent=2, default=str)

    print(f"\n{'=' * 60}")
    print(f"  Run {run_id} complete: {len(valid_rounds)}/{len(queries)} queries in {elapsed:.1f}s")
    print(f"  Saved: {run_path}")
    print(f"{'=' * 60}")

    return run_result


# ─── Phase 4: Metric Computation ────────────────────────────────────────────


def precision_at_k(scores: np.ndarray, k: int, threshold: int = RELEVANCE_THRESHOLD) -> float:
    """Fraction of top-K results that are relevant.

    Args:
        scores: Relevance scores ordered by rank (0-3 scale).
        k: Cutoff depth.
        threshold: Minimum score to count as relevant.

    Returns:
        Precision value between 0.0 and 1.0.
    """
    if k == 0:
        return 0.0
    top_k = scores[:k]
    return float(np.sum(top_k >= threshold) / k)


def recall_at_k(
    scores: np.ndarray, k: int, total_relevant: int, threshold: int = RELEVANCE_THRESHOLD
) -> float:
    """Fraction of all relevant items found in top-K.

    Args:
        scores: Relevance scores ordered by rank.
        k: Cutoff depth.
        total_relevant: Total relevant items (estimated from both configs).
        threshold: Minimum score to count as relevant.

    Returns:
        Recall value between 0.0 and 1.0.
    """
    if total_relevant == 0:
        return 0.0
    top_k = scores[:k]
    return float(np.sum(top_k >= threshold) / total_relevant)


def f1_score(precision: float, recall: float) -> float:
    """Harmonic mean of precision and recall."""
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def reciprocal_rank(scores: np.ndarray, threshold: int = RELEVANCE_THRESHOLD) -> float:
    """Reciprocal rank of the first relevant result.

    Args:
        scores: Relevance scores ordered by rank.
        threshold: Minimum score to count as relevant.

    Returns:
        1/rank of first relevant result, or 0.0 if none found.
    """
    positions = np.where(scores >= threshold)[0]
    if len(positions) == 0:
        return 0.0
    return 1.0 / (positions[0] + 1)  # 1-based rank


def ndcg_at_k(scores: np.ndarray, k: int) -> float:
    """Normalized Discounted Cumulative Gain using graded relevance.

    Uses the actual 0-3 scores directly — a score of 3 at rank 1 is worth
    more than a score of 3 at rank 10. This is the showcase metric for
    the ablation study.

    Args:
        scores: Relevance scores ordered by rank (0-3 scale).
        k: Cutoff depth.

    Returns:
        nDCG value between 0.0 and 1.0.
    """
    scores_k = scores[:k].astype(float)
    if len(scores_k) == 0:
        return 0.0

    # Pad if fewer than k results
    if len(scores_k) < k:
        scores_k = np.pad(scores_k, (0, k - len(scores_k)))

    # DCG: sum of score_i / log2(rank_i + 1), rank is 1-based
    ranks = np.arange(1, k + 1)
    discounts = np.log2(ranks + 1)
    dcg = float(np.sum(scores_k / discounts))

    # IDCG: ideal ranking (scores sorted descending)
    ideal_scores = np.sort(scores_k)[::-1]
    idcg = float(np.sum(ideal_scores / discounts))

    if idcg == 0:
        return 0.0
    return dcg / idcg


def compute_metrics(
    relevance_scores: list[int],
    total_relevant: int,
    k_values: list[int] | None = None,
) -> dict:
    """Compute all retrieval metrics for one config's results.

    Args:
        relevance_scores: 0-3 grades ordered by rank.
        total_relevant: Estimated total relevant items.
        k_values: Cutoff depths to evaluate (default: [5, 10]).

    Returns:
        Dict with precision_at_5, precision_at_10, recall_at_10,
        f1_at_10, mrr, ndcg_at_5, ndcg_at_10.
    """
    ks = k_values or K_VALUES
    scores = np.array(relevance_scores, dtype=int)
    metrics: dict[str, float] = {}

    for k in ks:
        p = precision_at_k(scores, k)
        r = recall_at_k(scores, k, total_relevant)
        metrics[f"precision_at_{k}"] = round(p, 4)
        metrics[f"recall_at_{k}"] = round(r, 4)
        metrics[f"f1_at_{k}"] = round(f1_score(p, r), 4)
        metrics[f"ndcg_at_{k}"] = round(ndcg_at_k(scores, k), 4)

    metrics["mrr"] = round(reciprocal_rank(scores), 4)

    return metrics


# ─── Phase 4: Report Generation ─────────────────────────────────────────────


def _bootstrap_ci(
    deltas: np.ndarray, n_bootstrap: int = 10000, ci: float = 0.95
) -> tuple[float, float]:
    """Bootstrap confidence interval for mean of paired differences.

    Args:
        deltas: Array of per-round differences (Config B - Config A).
        n_bootstrap: Number of bootstrap samples.
        ci: Confidence level (0.95 = 95% CI).

    Returns:
        Tuple of (lower_bound, upper_bound).
    """
    rng = np.random.default_rng(42)
    boot_means = np.array([
        rng.choice(deltas, size=len(deltas), replace=True).mean()
        for _ in range(n_bootstrap)
    ])
    alpha = (1 - ci) / 2
    return float(np.percentile(boot_means, alpha * 100)), float(
        np.percentile(boot_means, (1 - alpha) * 100)
    )


def compute_and_report(run_path: str, judgments_path: str) -> dict:
    """Phase 4: Load run + judgments, compute metrics, generate report.

    Args:
        run_path: Path to run_{id}.json.
        judgments_path: Path to judgments_{id}.json.

    Returns:
        Full evaluation result dict.
    """
    with open(run_path) as f:
        run = json.load(f)
    with open(judgments_path) as f:
        judgments = json.load(f)

    # Build judgment lookup: query_id → {uid: score}
    judgment_map: dict[str, dict[str, int]] = {}
    for jround in judgments.get("rounds", []):
        qid = jround["query_id"]
        judgment_map[qid] = {
            uid: j["score"] for uid, j in jround.get("judgments", {}).items()
        }

    # Compute metrics per round
    round_metrics: list[dict] = []

    for rnd in run.get("rounds", []):
        if rnd.get("skipped"):
            continue

        qid = rnd["query_id"]
        scores = judgment_map.get(qid, {})

        if not scores:
            continue

        # Get relevance scores for Config A and Config B results
        a_scores = [scores.get(r["uid"], 0) for r in rnd["config_a"]["results"]]
        b_scores = [scores.get(r["uid"], 0) for r in rnd["config_b"]["results"]]

        # total_relevant = unique UIDs with score >= threshold across both configs
        all_uids_scored = set()
        for r in rnd["config_a"]["results"] + rnd["config_b"]["results"]:
            if scores.get(r["uid"], 0) >= RELEVANCE_THRESHOLD:
                all_uids_scored.add(r["uid"])
        total_relevant = len(all_uids_scored)

        a_metrics = compute_metrics(a_scores, total_relevant)
        b_metrics = compute_metrics(b_scores, total_relevant)

        round_metrics.append({
            "query_id": qid,
            "query_type": rnd["query_type"],
            "center_name": rnd["center_name"],
            "n_candidates_a": rnd["config_a"]["n_candidates"],
            "n_candidates_b": rnd["config_b"]["n_candidates"],
            "total_relevant": total_relevant,
            "filters_relaxed": len(rnd["config_b"].get("filters_relaxed", [])),
            "config_a": a_metrics,
            "config_b": b_metrics,
        })

    # Aggregate across rounds
    metric_keys = [
        "precision_at_5", "precision_at_10", "recall_at_10",
        "f1_at_10", "ndcg_at_5", "ndcg_at_10", "mrr",
    ]

    summary: dict[str, dict] = {}
    for key in metric_keys:
        a_vals = np.array([r["config_a"][key] for r in round_metrics])
        b_vals = np.array([r["config_b"][key] for r in round_metrics])
        deltas = b_vals - a_vals

        ci_low, ci_high = _bootstrap_ci(deltas) if len(deltas) >= 3 else (0.0, 0.0)

        summary[key] = {
            "config_a_mean": round(float(a_vals.mean()), 4),
            "config_a_std": round(float(a_vals.std()), 4),
            "config_b_mean": round(float(b_vals.mean()), 4),
            "config_b_std": round(float(b_vals.std()), 4),
            "delta_mean": round(float(deltas.mean()), 4),
            "ci_95_low": round(ci_low, 4),
            "ci_95_high": round(ci_high, 4),
            "b_wins": int(np.sum(deltas > 0)),
            "a_wins": int(np.sum(deltas < 0)),
            "ties": int(np.sum(deltas == 0)),
        }

    # Per-query-type breakdown
    from collections import defaultdict

    type_metrics: dict[str, list] = defaultdict(list)
    for r in round_metrics:
        type_metrics[r["query_type"]].append(r)

    type_summary: dict[str, dict] = {}
    for qtype, rounds in type_metrics.items():
        a_ndcg = np.mean([r["config_a"]["ndcg_at_10"] for r in rounds])
        b_ndcg = np.mean([r["config_b"]["ndcg_at_10"] for r in rounds])
        type_summary[qtype] = {
            "n_rounds": len(rounds),
            "a_ndcg_at_10": round(float(a_ndcg), 4),
            "b_ndcg_at_10": round(float(b_ndcg), 4),
            "delta": round(float(b_ndcg - a_ndcg), 4),
        }

    result = {
        "run_id": run["run_id"],
        "n_rounds": len(round_metrics),
        "summary": summary,
        "per_query_type": type_summary,
        "round_details": round_metrics,
    }

    # Generate markdown report
    report = _generate_report(result)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "evaluation.md"
    with open(report_path, "w") as f:
        f.write(report)

    # Save full result
    result_path = EVAL_DIR / f"result_{run['run_id']}.json"
    with open(result_path, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\n  Report saved: {report_path}")
    print(f"  Result saved: {result_path}")

    # Print headline metrics
    print(f"\n{'=' * 60}")
    print("  HEADLINE METRICS")
    print(f"{'=' * 60}")
    for key in metric_keys:
        s = summary[key]
        delta_pct = (
            f"+{s['delta_mean']/s['config_a_mean']*100:.1f}%"
            if s["config_a_mean"] > 0
            else "N/A"
        )
        print(
            f"  {key:20s}  A={s['config_a_mean']:.3f}  B={s['config_b_mean']:.3f}"
            f"  Δ={s['delta_mean']:+.3f} ({delta_pct})"
            f"  [{s['b_wins']}W/{s['a_wins']}L/{s['ties']}T]"
        )

    return result


def _generate_report(result: dict) -> str:
    """Generate markdown evaluation report for Substack.

    Args:
        result: Full evaluation result from compute_and_report().

    Returns:
        Markdown string.
    """
    s = result["summary"]
    n = result["n_rounds"]

    lines = [
        "# Evaluation Report: Filter-Then-Search vs Pure Semantic Search",
        "",
        f"**Run:** {result['run_id']}  ",
        f"**Rounds:** {n}  ",
        f"**Relevance threshold:** score >= {RELEVANCE_THRESHOLD} (on 0-3 scale)  ",
        f"**Judge:** Claude Opus 4.6 (Claude Code)  ",
        "",
        "---",
        "",
        "## Summary",
        "",
        "| Metric | Baseline (A) | Filter+Search (B) | Delta | Improvement | W/L/T |",
        "|--------|-------------|-------------------|-------|-------------|-------|",
    ]

    metric_labels = {
        "precision_at_5": "Precision@5",
        "precision_at_10": "Precision@10",
        "recall_at_10": "Recall@10",
        "f1_at_10": "F1@10",
        "ndcg_at_5": "nDCG@5",
        "ndcg_at_10": "nDCG@10",
        "mrr": "MRR",
    }

    for key, label in metric_labels.items():
        m = s[key]
        delta_pct = (
            f"+{m['delta_mean']/m['config_a_mean']*100:.1f}%"
            if m["config_a_mean"] > 0
            else "N/A"
        )
        lines.append(
            f"| {label} | {m['config_a_mean']:.3f} ± {m['config_a_std']:.3f} "
            f"| {m['config_b_mean']:.3f} ± {m['config_b_std']:.3f} "
            f"| {m['delta_mean']:+.3f} | {delta_pct} "
            f"| {m['b_wins']}W/{m['a_wins']}L/{m['ties']}T |"
        )

    # Per-query-type breakdown
    lines.extend([
        "",
        "---",
        "",
        "## Per Query Type (nDCG@10)",
        "",
        "| Query Type | Baseline (A) | Filter+Search (B) | Delta | N |",
        "|-----------|-------------|-------------------|-------|---|",
    ])

    for qtype, ts in sorted(result["per_query_type"].items()):
        lines.append(
            f"| {qtype} | {ts['a_ndcg_at_10']:.3f} "
            f"| {ts['b_ndcg_at_10']:.3f} "
            f"| {ts['delta']:+.3f} | {ts['n_rounds']} |"
        )

    # Statistical significance
    lines.extend([
        "",
        "---",
        "",
        "## Statistical Significance (Bootstrap 95% CI)",
        "",
        "| Metric | Mean Delta | 95% CI | Significant? |",
        "|--------|-----------|--------|-------------|",
    ])

    for key, label in metric_labels.items():
        m = s[key]
        significant = "Yes" if m["ci_95_low"] > 0 else ("No" if m["ci_95_high"] < 0 else "Mixed")
        lines.append(
            f"| {label} | {m['delta_mean']:+.3f} "
            f"| [{m['ci_95_low']:+.3f}, {m['ci_95_high']:+.3f}] "
            f"| {significant} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "Data source: ZEFIX — Federal Commercial Registry Office (FCRO). "
        "Open use, must provide the source.",
    ])

    return "\n".join(lines)


# ─── CLI Entry Point ─────────────────────────────────────────────────────────


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python -m b2b_text_gen.evaluate run              # Phase 2: retrieval")
        print("  python -m b2b_text_gen.evaluate report --run 001  # Phase 4: metrics")
        sys.exit(1)

    command = sys.argv[1]

    if command == "run":
        run_retrieval()

    elif command == "report":
        if "--run" not in sys.argv:
            print("Usage: python -m b2b_text_gen.evaluate report --run 001")
            sys.exit(1)
        run_id = sys.argv[sys.argv.index("--run") + 1]
        run_path = EVAL_DIR / f"run_{run_id}.json"
        judgments_path = EVAL_DIR / f"judgments_{run_id}.json"

        if not run_path.exists():
            print(f"Run file not found: {run_path}")
            sys.exit(1)
        if not judgments_path.exists():
            print(f"Judgments file not found: {judgments_path}")
            print("Run the judging session in Claude Code first.")
            sys.exit(1)

        compute_and_report(str(run_path), str(judgments_path))

    else:
        print(f"Unknown command: {command}")
        print("Use 'run' or 'report'")
        sys.exit(1)
