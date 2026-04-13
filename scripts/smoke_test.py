"""Smoke test: collect 5 companies and run one evaluation round.

Quick validation that the full pipeline works end-to-end:
1. Select 5 diverse companies from the pool
2. Run collection pipeline (ZEFIX + Crawl4AI + LLM extraction)
3. Run evaluation (embed + retrieve + LLM judge)
4. Print results

Usage:
    python scripts/smoke_test.py
"""

import asyncio
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# 5 diverse companies for smoke test — hand-picked for sector variety
SMOKE_TEST_COMPANIES = [
    # Manufacturing — plastic cases
    {"uid": "CHE102473516", "website": "https://www.plaston.com"},
    # IT / Software — ERP
    {"uid": "CHE112828934", "website": "https://www.abacus.ch"},
    # Food — organic juices
    {"uid": "CHE110225506", "website": "https://www.biotta.ch"},
    # Engineering / Metal — wire ropes
    {"uid": "CHE105927241", "website": "https://www.fatzer.com"},
    # Construction / Building
    {"uid": "CHE107091814", "website": "https://www.stutz.ch"},
]


async def main():
    from b2b_text_gen.collect import collect_companies

    print("=" * 60)
    print("SMOKE TEST: 5 companies, full pipeline")
    print("=" * 60)

    # Step 1: Collect data
    print("\n--- Step 1: Data Collection ---")
    results = await collect_companies(SMOKE_TEST_COMPANIES)
    print(f"\nCollected {len(results)} companies")

    # Step 2: Run evaluation
    print("\n--- Step 2: Evaluation ---")
    from b2b_text_gen.evaluate import run_evaluation

    eval_result = run_evaluation()

    # Step 3: Summary
    print("\n--- Summary ---")
    print(f"Score: {eval_result['score']:.4f}")
    print(f"Time: {eval_result['elapsed_seconds']:.1f}s")
    print(f"Companies: {eval_result['num_companies']}")

    for sample in eval_result["samples"]:
        n_yes = sum(
            1 for m in sample["matches"]
            if m.get("judge_verdict") == "yes"
        )
        n_total = len(sample["matches"])
        n_missed = len(sample.get("missed", []))
        print(
            f"  Sample {sample['sample_id']}: "
            f"{n_yes}/{n_total} correct matches, "
            f"{n_missed} missed, "
            f"score={sample['sample_score']:.4f}"
        )


if __name__ == "__main__":
    asyncio.run(main())
