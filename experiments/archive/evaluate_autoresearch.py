"""Evaluation harness for the autoresearch loop.

FIXED — the agent CANNOT modify this file.

Center company approach:
1. Pick a random "center" company (the customer)
2. Pick a random pool of K companies around it
3. Ask LLM: "Which of these could supply the center company?" → expected suppliers
4. Generate texts with templates.py, embed, retrieve
5. Compare retrieval top-N vs expected suppliers → precision, recall, F1
6. Repeat with different center companies for variance reduction

This is much cleaner than all-vs-all matching because:
- Each round has a clear question: "Can we find this company's suppliers?"
- LLM judge task is natural: "Who could supply X?" (not "rate 100 pairs")
- Precision AND recall are meaningful
"""

import inspect
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from b2b_text_gen.embed import embed_texts, similarity_matrix
from b2b_text_gen.judge import evaluate_retrieval, find_expected_suppliers
from templates import generate_demand_text, generate_supply_text

# ─── Config ──────────────────────────────────────────────────────────────────

DATA_DIR = Path("data/raw")
EXPERIMENTS_DIR = Path("experiments")
RUNS_DIR = EXPERIMENTS_DIR / "runs"

POOL_SIZE = 30         # Companies in each evaluation pool (center + candidates)
NUM_ROUNDS = 3         # Different center companies per evaluation
TOP_K = 10             # Retrieval depth: top matches to compare against expected


def _load_companies() -> list[dict]:
    """Load all company JSONs from data/raw/."""
    companies = []
    for path in sorted(DATA_DIR.glob("*.json")):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        # Skip companies with no extraction (scrape failures)
        if data.get("extraction"):
            companies.append(data)
    return companies


def _get_next_run_id() -> int:
    """Get the next run number from existing experiment files."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(RUNS_DIR.glob("*.json"))
    if not existing:
        return 1
    nums = []
    for p in existing:
        try:
            nums.append(int(p.stem.split("_")[0]))
        except ValueError:
            pass
    return max(nums, default=0) + 1


def evaluate_round(
    center: dict,
    pool: list[dict],
    round_id: int,
) -> dict:
    """Run one evaluation round with a center company.

    Args:
        center: The "customer" company looking for suppliers.
        pool: List of candidate companies (excluding center).
        round_id: Identifier for this round.

    Returns:
        Dict with scores, matches, and expected suppliers.
    """
    center_name = center["company"].get("name", center["uid"])
    print(f"    Center: {center_name}")

    # Step 1: Ask LLM what suppliers to expect
    expected = find_expected_suppliers(center, pool)
    print(f"    Expected suppliers: {len(expected)}")
    for s in expected:
        print(f"      - {s['name']} ({s.get('confidence', '?')}): {s.get('reason', '')[:60]}")

    if not expected:
        # LLM found no suppliers — skip this round (pool was unlucky)
        return {
            "round_id": round_id,
            "center_uid": center["uid"],
            "center_name": center_name,
            "pool_size": len(pool),
            "expected_suppliers": [],
            "retrieval_results": [],
            "evaluation": {"precision": 0, "recall": 1, "f1": 0, "n_expected": 0},
            "skipped": True,
        }

    # Step 2: Generate texts
    center_demand = generate_demand_text(center["company"], center.get("extraction"))
    pool_supply_texts = [
        generate_supply_text(c["company"], c.get("extraction")) for c in pool
    ]
    pool_uids = [c["uid"] for c in pool]

    # Step 3: Embed
    demand_emb = embed_texts([center_demand])  # (1, dim)
    supply_embs = embed_texts(pool_supply_texts)  # (N, dim)

    # Step 4: Retrieval — center's demand vs all supply texts
    sim = similarity_matrix(demand_emb, supply_embs)  # (1, N)
    scores = sim[0]

    # Top-K indices
    top_indices = np.argsort(scores)[::-1][:TOP_K]
    retrieved_uids = [pool_uids[i] for i in top_indices]

    retrieval_results = []
    for rank, idx in enumerate(top_indices):
        retrieval_results.append({
            "rank": rank + 1,
            "uid": pool_uids[idx],
            "name": pool[idx]["company"].get("name", pool[idx]["uid"]),
            "supply_text": pool_supply_texts[idx][:200],
            "similarity": float(scores[idx]),
        })

    # Step 5: Compare retrieval vs expected
    evaluation = evaluate_retrieval(retrieved_uids, expected)

    print(f"    Retrieval: P={evaluation['precision']:.3f} R={evaluation['recall']:.3f} F1={evaluation['f1']:.3f}")

    return {
        "round_id": round_id,
        "center_uid": center["uid"],
        "center_name": center_name,
        "center_demand_text": center_demand[:300],
        "pool_size": len(pool),
        "expected_suppliers": expected,
        "retrieval_results": retrieval_results,
        "evaluation": evaluation,
        "skipped": False,
    }


def run_evaluation() -> dict:
    """Full evaluation: multiple rounds with different center companies."""
    all_companies = _load_companies()
    print(f"  [eval] Loaded {len(all_companies)} companies")

    if len(all_companies) < POOL_SIZE:
        print(f"  WARNING: Only {len(all_companies)} companies, need {POOL_SIZE}")

    run_id = _get_next_run_id()
    start_time = time.time()
    rounds = []

    for r in range(NUM_ROUNDS):
        print(f"\n  [eval] Round {r + 1}/{NUM_ROUNDS}")

        # Sample pool + pick center
        pool_size = min(POOL_SIZE, len(all_companies))
        sampled = random.sample(all_companies, pool_size)
        center = sampled[0]
        pool = sampled[1:]

        result = evaluate_round(center, pool, r + 1)
        rounds.append(result)

    # Average F1 across non-skipped rounds
    valid_rounds = [r for r in rounds if not r.get("skipped")]
    if valid_rounds:
        avg_f1 = sum(r["evaluation"]["f1"] for r in valid_rounds) / len(valid_rounds)
        avg_precision = sum(r["evaluation"]["precision"] for r in valid_rounds) / len(valid_rounds)
        avg_recall = sum(r["evaluation"]["recall"] for r in valid_rounds) / len(valid_rounds)
    else:
        avg_f1 = avg_precision = avg_recall = 0.0

    elapsed = time.time() - start_time

    # Snapshot current template code
    supply_code = inspect.getsource(generate_supply_text)
    demand_code = inspect.getsource(generate_demand_text)

    run_result = {
        "run_id": f"{run_id:03d}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "score": round(avg_f1, 4),
        "precision": round(avg_precision, 4),
        "recall": round(avg_recall, 4),
        "elapsed_seconds": round(elapsed, 1),
        "num_companies": len(all_companies),
        "pool_size": POOL_SIZE,
        "num_rounds": NUM_ROUNDS,
        "valid_rounds": len(valid_rounds),
        "rounds": rounds,
        "templates_snapshot": {
            "supply_text_code": supply_code,
            "demand_text_code": demand_code,
        },
    }

    # Save full run details
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    run_path = RUNS_DIR / f"{run_id:03d}.json"
    with open(run_path, "w", encoding="utf-8") as f:
        json.dump(run_result, f, ensure_ascii=False, indent=2, default=str)

    # Print the metric line — autoresearch loop greps for this
    print(f"\nMETRIC score={avg_f1:.4f} precision={avg_precision:.4f} recall={avg_recall:.4f}")
    print(f"  [eval] Run {run_id:03d} complete in {elapsed:.1f}s → {run_path}")

    return run_result


if __name__ == "__main__":
    run_evaluation()
