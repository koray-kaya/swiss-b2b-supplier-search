"""Compare E5 vs Arctic embedding models on retrieval quality.

Loads pre-computed embeddings from both models and compares:
- Which suppliers each model retrieves for the same demand query
- Similarity score distributions
- Agreement between models (do they find the same companies?)

Usage:
    python scripts/compare_models.py
    python scripts/compare_models.py --rounds 10
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from b2b_text_gen.embed import similarity_matrix

PROJECT_DIR = Path(__file__).parent.parent
EMBEDDINGS_DIR = PROJECT_DIR / "data" / "embeddings"
CORPUS_PATH = PROJECT_DIR / "data" / "corpus_texts.json"

TOP_K = 5


def load_embeddings(model_name: str) -> dict:
    """Load pre-computed embeddings from .npz file.

    Args:
        model_name: "e5" or "arctic".

    Returns:
        Dict with supply_embeddings, demand_embeddings, uids, names.
    """
    path = EMBEDDINGS_DIR / f"{model_name}.npz"
    data = np.load(path, allow_pickle=True)
    return {
        "supply": data["supply_embeddings"],
        "demand": data["demand_embeddings"],
        "uids": data["uids"],
        "names": data["names"],
    }


def load_corpus_texts() -> dict[str, dict]:
    """Load corpus texts keyed by UID for display."""
    with open(CORPUS_PATH, encoding="utf-8") as f:
        data = json.load(f)
    return {item["uid"]: item for item in data}


def retrieve_top_k(
    query_embedding: np.ndarray,
    passage_embeddings: np.ndarray,
    k: int,
) -> list[tuple[int, float]]:
    """Find top-K most similar passages for a single query.

    Args:
        query_embedding: (1, dim) or (dim,) query vector.
        passage_embeddings: (N, dim) corpus vectors.
        k: Number of results to return.

    Returns:
        List of (index, similarity_score) tuples, sorted by score descending.
    """
    if query_embedding.ndim == 1:
        query_embedding = query_embedding.reshape(1, -1)

    scores = similarity_matrix(query_embedding, passage_embeddings)[0]
    top_indices = np.argsort(scores)[::-1][:k]
    return [(int(idx), float(scores[idx])) for idx in top_indices]


def compare_one_company(
    center_idx: int,
    e5_data: dict,
    arctic_data: dict,
    corpus_texts: dict,
) -> dict:
    """Compare retrieval results for one center company across both models.

    Args:
        center_idx: Index of the center (demand) company.
        e5_data: E5 embeddings dict.
        arctic_data: Arctic embeddings dict.
        corpus_texts: Corpus texts keyed by UID.

    Returns:
        Comparison result dict.
    """
    uid = str(e5_data["uids"][center_idx])
    name = str(e5_data["names"][center_idx])
    corpus_entry = corpus_texts.get(uid, {})
    demand_text = corpus_entry.get("demand_text", "")

    # Exclude the center company from supply candidates
    # (a company shouldn't match itself)
    n = len(e5_data["supply"])
    mask = np.ones(n, dtype=bool)
    mask[center_idx] = False

    e5_supply_filtered = e5_data["supply"][mask]
    arctic_supply_filtered = arctic_data["supply"][mask]
    filtered_uids = e5_data["uids"][mask]
    filtered_names = e5_data["names"][mask]

    # Retrieve top-K from each model
    e5_results = retrieve_top_k(
        e5_data["demand"][center_idx], e5_supply_filtered, TOP_K
    )
    arctic_results = retrieve_top_k(
        arctic_data["demand"][center_idx], arctic_supply_filtered, TOP_K
    )

    # Format results
    e5_matches = [
        {"rank": r + 1, "name": str(filtered_names[idx]), "score": round(score, 4)}
        for r, (idx, score) in enumerate(e5_results)
    ]
    arctic_matches = [
        {"rank": r + 1, "name": str(filtered_names[idx]), "score": round(score, 4)}
        for r, (idx, score) in enumerate(arctic_results)
    ]

    # Agreement: how many of top-K are the same across models?
    e5_uids = {str(filtered_uids[idx]) for idx, _ in e5_results}
    arctic_uids = {str(filtered_uids[idx]) for idx, _ in arctic_results}
    overlap = e5_uids & arctic_uids

    return {
        "center_name": name,
        "center_uid": uid,
        "demand_text": demand_text[:150],
        "e5_matches": e5_matches,
        "arctic_matches": arctic_matches,
        "agreement": len(overlap),
        "agreement_pct": round(len(overlap) / TOP_K * 100),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare E5 vs Arctic retrieval")
    parser.add_argument(
        "--rounds", type=int, default=5, help="Number of companies to compare"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)

    # Load data
    print("Loading embeddings...")
    e5_data = load_embeddings("e5")
    arctic_data = load_embeddings("arctic")
    corpus_texts = load_corpus_texts()
    n_companies = len(e5_data["uids"])
    print(f"  {n_companies} companies, both models loaded\n")

    # Sample center companies
    center_indices = random.sample(range(n_companies), min(args.rounds, n_companies))

    # Compare
    results = []
    for i, center_idx in enumerate(center_indices):
        result = compare_one_company(center_idx, e5_data, arctic_data, corpus_texts)
        results.append(result)

        print(f"{'=' * 70}")
        print(f"[{i + 1}/{len(center_indices)}] {result['center_name']}")
        print(f"Demand: {result['demand_text']}...")
        print()

        # Side-by-side display
        print(f"  {'E5':^33} | {'Arctic':^33}")
        print(f"  {'-' * 33} | {'-' * 33}")
        for rank in range(TOP_K):
            e5_m = result["e5_matches"][rank]
            arc_m = result["arctic_matches"][rank]
            e5_str = f"{e5_m['name'][:25]:<25} {e5_m['score']:.3f}"
            arc_str = f"{arc_m['name'][:25]:<25} {arc_m['score']:.3f}"
            print(f"  {rank + 1}. {e5_str} | {rank + 1}. {arc_str}")

        print(f"\n  Agreement: {result['agreement']}/{TOP_K} ({result['agreement_pct']}%)\n")

    # Overall summary
    avg_agreement = sum(r["agreement"] for r in results) / len(results)
    avg_agreement_pct = sum(r["agreement_pct"] for r in results) / len(results)

    e5_avg_top1 = sum(r["e5_matches"][0]["score"] for r in results) / len(results)
    arctic_avg_top1 = sum(r["arctic_matches"][0]["score"] for r in results) / len(results)

    e5_avg_top5 = sum(
        sum(m["score"] for m in r["e5_matches"]) / TOP_K for r in results
    ) / len(results)
    arctic_avg_top5 = sum(
        sum(m["score"] for m in r["arctic_matches"]) / TOP_K for r in results
    ) / len(results)

    print(f"{'=' * 70}")
    print(f"SUMMARY ({len(results)} rounds)")
    print(f"{'=' * 70}")
    print(f"  Average agreement:    {avg_agreement:.1f}/{TOP_K} ({avg_agreement_pct:.0f}%)")
    print(f"  Avg top-1 score:      E5={e5_avg_top1:.4f}  Arctic={arctic_avg_top1:.4f}")
    print(f"  Avg top-5 score:      E5={e5_avg_top5:.4f}  Arctic={arctic_avg_top5:.4f}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
