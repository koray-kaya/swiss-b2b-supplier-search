"""Embed the full company corpus and save as .npz files.

Reads corpus texts from data/corpus_texts.json, embeds them using the
selected model (E5 or Arctic), and saves the result to data/embeddings/.

Each .npz file contains:
    - supply_embeddings: (N, 1024) float32 array
    - demand_embeddings: (N, 1024) float32 array
    - uids: (N,) array of company UIDs (matching row order)

Usage:
    python scripts/build_embeddings.py                  # Arctic (default)
    python scripts/build_embeddings.py --model e5       # E5 local
    python scripts/build_embeddings.py --model arctic   # Arctic via CSCS
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from b2b_text_gen.embed import get_model

PROJECT_DIR = Path(__file__).parent.parent
CORPUS_PATH = PROJECT_DIR / "data" / "corpus_texts.json"
EMBEDDINGS_DIR = PROJECT_DIR / "data" / "embeddings"


def load_corpus() -> tuple[list[str], list[str], list[str], list[str]]:
    """Load corpus texts and return parallel lists.

    Returns:
        Tuple of (uids, names, supply_texts, demand_texts).

    Raises:
        FileNotFoundError: If corpus_texts.json does not exist.
    """
    with open(CORPUS_PATH, encoding="utf-8") as f:
        data = json.load(f)

    uids = []
    names = []
    supply_texts = []
    demand_texts = []

    skipped = 0
    for company in data:
        supply = company.get("supply_text", "").strip()
        demand = company.get("demand_text", "").strip()

        # Skip companies with empty texts — they produce meaningless embeddings
        if not supply or not demand:
            skipped += 1
            continue

        uids.append(company["uid"])
        names.append(company["name"])
        supply_texts.append(supply)
        demand_texts.append(demand)

    if skipped > 0:
        print(f"  Skipped {skipped} companies with empty texts")

    return uids, names, supply_texts, demand_texts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Embed company corpus and save as .npz"
    )
    parser.add_argument(
        "--model",
        choices=["e5", "arctic"],
        default="arctic",
        help="Embedding model to use (default: arctic)",
    )
    args = parser.parse_args()

    # Load corpus
    print(f"Loading corpus from {CORPUS_PATH}")
    uids, names, supply_texts, demand_texts = load_corpus()
    print(f"  {len(uids)} companies loaded\n")

    # Initialize model
    print(f"Initializing model: {args.model}")
    model = get_model(args.model)
    print(f"  {model.name} (dim={model.dim})\n")

    # Embed supply texts (these are passages — corpus side)
    print(f"Embedding {len(supply_texts)} supply texts...")
    t0 = time.time()
    supply_embeddings = model.embed_passages(supply_texts)
    supply_time = time.time() - t0
    print(f"  Done in {supply_time:.1f}s — shape {supply_embeddings.shape}\n")

    # Embed demand texts (these are also passages — stored in corpus)
    print(f"Embedding {len(demand_texts)} demand texts...")
    t0 = time.time()
    demand_embeddings = model.embed_passages(demand_texts)
    demand_time = time.time() - t0
    print(f"  Done in {demand_time:.1f}s — shape {demand_embeddings.shape}\n")

    # Save to .npz
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = EMBEDDINGS_DIR / f"{args.model}.npz"

    np.savez(
        output_path,
        supply_embeddings=supply_embeddings,
        demand_embeddings=demand_embeddings,
        uids=np.array(uids),
        names=np.array(names),
    )

    file_size_kb = output_path.stat().st_size / 1024
    print(f"Saved to {output_path} ({file_size_kb:.0f} KB)")

    # Summary
    total_time = supply_time + demand_time
    print(f"\n{'=' * 50}")
    print(f"Model:    {model.name}")
    print(f"Companies: {len(uids)}")
    print(f"Dimension: {model.dim}")
    print(f"Time:     {total_time:.1f}s ({total_time / len(uids):.2f}s per company)")
    print(f"File:     {output_path.name} ({file_size_kb:.0f} KB)")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    main()
