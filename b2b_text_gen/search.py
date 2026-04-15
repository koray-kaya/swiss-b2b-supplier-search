"""Search engine: metadata pre-filtering + cosine similarity over embeddings.

Implements the filter-then-search pattern from self-querying retrieval:
1. ZEFIX metadata filters narrow candidates (city, canton, legal_form, capital)
2. Cosine similarity ranks remaining candidates by semantic match

Only ZEFIX registry fields are used for hard filtering — these are 100%
reliable. LLM-extracted fields (certifications, technologies) flow through
semantic search via HyDE instead, avoiding false negatives from incomplete
extraction. See QAM (arXiv:2508.04683) and Metadata-for-RAG (arXiv:2601.11863).

Dense-only search (no BM25) — at 247 documents, HyDE already bridges the
vocabulary gap that hybrid search would address at larger scale.

References:
    - QAM: "Query Attribute Modeling" (arXiv:2508.04683, Aug 2025)
    - MetaRAG: arXiv:2512.05411 (Dec 2025)
    - Metadata-Driven RAG: arXiv:2510.24402 (Oct 2025)
    - HyDE: Gao et al. (arXiv:2212.10496, Dec 2022)

Data source: ZEFIX — Federal Commercial Registry Office (FCRO).
Open use, must provide the source.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from b2b_text_gen.collect import format_uid, strip_uid

# ─── Config ──────────────────────────────────────────────────────────────────

PROJECT_DIR = Path(__file__).parent.parent
EMBEDDINGS_DIR = PROJECT_DIR / "data" / "embeddings"
RAW_DIR = PROJECT_DIR / "data" / "raw"
CORPUS_PATH = PROJECT_DIR / "data" / "corpus_texts.json"

DEFAULT_TOP_K = 10
MIN_CANDIDATES_BEFORE_RELAXATION = 5

# Progressive relaxation order: least semantically relevant first.
# legal_form (AG/GmbH) rarely matters; location filters are more useful.
# Only ZEFIX registry fields — cert/tech handled by semantic search.
FILTER_RELAXATION_ORDER = [
    "legal_form",
    "min_capital",
    "city",
    "canton",
]


# ─── Data Structures ────────────────────────────────────────────────────────


@dataclass
class CompanyIndex:
    """Pre-loaded search index: embeddings + metadata for all companies.

    Joins three data sources by UID:
    - data/embeddings/{model}.npz → embedding vectors + uids + names
    - data/raw/*.json → 7 metadata fields per company
    - data/corpus_texts.json → supply_text for chatbot display

    This stays in memory for the chatbot session (~1MB for 247 companies).
    """

    supply_embeddings: np.ndarray  # (N, 1024) float32, L2-normalized
    demand_embeddings: np.ndarray  # (N, 1024) float32, L2-normalized
    uids: list[str]  # length N, formatted UIDs (CHE-xxx.xxx.xxx)
    names: list[str]  # length N, company names
    metadata: dict[str, dict]  # uid → {city, canton, legal_form, capital}
    supply_texts: dict[str, str]  # uid → supply_text for display
    uid_to_idx: dict[str, int]  # uid → row index in embedding arrays


@dataclass
class SearchResult:
    """A single search result with ranking information."""

    uid: str
    name: str
    score: float  # cosine similarity (0-1 for normalized vectors)
    rank: int  # 1-based rank
    supply_text: str  # corpus supply_text for chatbot display
    metadata: dict  # company metadata (city, canton, legal_form, capital)


@dataclass
class SearchResponse:
    """Complete search response with results and diagnostics.

    Serves both Module 4 (evaluation needs uid + score) and
    Module 5 (chatbot needs name + supply_text + metadata).
    """

    results: list[SearchResult]
    query_type: str
    n_candidates: int  # how many passed filters (before cosine)
    n_total: int  # total corpus size
    filters_applied: dict  # active filters after any relaxation
    filters_relaxed: list[str] = field(default_factory=list)  # warnings
    hyde_text: str = ""  # for debugging/display


# ─── Index Loading ───────────────────────────────────────────────────────────


def _extract_metadata(raw: dict) -> dict:
    """Pull ZEFIX registry fields from a raw company JSON.

    Only includes fields from the official ZEFIX commercial registry,
    which are 100% reliable for hard filtering. LLM-extracted fields
    (certifications, technologies, employee_range) are excluded — they
    flow through semantic search via HyDE instead.

    Args:
        raw: Parsed JSON from data/raw/{uid}.json.

    Returns:
        Dict with keys: city, canton, legal_form, capital.
        Missing values are None.
    """
    company = raw.get("company", {})

    return {
        "city": company.get("address_city"),
        "canton": company.get("address_canton"),
        "legal_form": company.get("legal_form"),
        "capital": company.get("capital"),
    }


def load_index(model: str = "arctic") -> CompanyIndex:
    """Load and join embeddings, metadata, and corpus texts into a search index.

    Three data sources are joined by UID:
    1. data/embeddings/{model}.npz → embedding arrays + uid list
    2. data/raw/{stripped_uid}.json → metadata for each company
    3. data/corpus_texts.json → supply_text for display

    Args:
        model: Which embedding model to load ("arctic" or "e5").

    Returns:
        CompanyIndex ready for search.

    Raises:
        FileNotFoundError: If embeddings file doesn't exist.
    """
    # 1. Load embeddings
    npz_path = EMBEDDINGS_DIR / f"{model}.npz"
    data = np.load(npz_path)

    supply_embeddings = data["supply_embeddings"]
    demand_embeddings = data["demand_embeddings"]
    uids = data["uids"].tolist()
    names = data["names"].tolist()

    n = len(uids)
    print(f"  Loaded {n} embeddings from {npz_path.name}")

    # 2. Load metadata from raw JSONs — join by UID
    metadata: dict[str, dict] = {}
    for uid in uids:
        stripped = strip_uid(uid)
        raw_path = RAW_DIR / f"{stripped}.json"

        if raw_path.exists():
            with open(raw_path) as f:
                raw = json.load(f)
            metadata[uid] = _extract_metadata(raw)
        else:
            # Edge case: CHE-.. or other non-standard UIDs
            metadata[uid] = {
                "city": None,
                "canton": None,
                "legal_form": None,
                "capital": None,
            }

    matched = sum(1 for m in metadata.values() if m["city"] is not None)
    print(f"  Matched {matched}/{n} companies with raw metadata")

    # 3. Load supply_texts from corpus — for chatbot display
    supply_texts: dict[str, str] = {}
    if CORPUS_PATH.exists():
        with open(CORPUS_PATH) as f:
            corpus = json.load(f)
        for entry in corpus:
            supply_texts[entry["uid"]] = entry.get("supply_text", "")
        print(f"  Loaded {len(supply_texts)} supply texts from corpus")

    # 4. Build UID-to-index mapping
    uid_to_idx = {uid: i for i, uid in enumerate(uids)}

    return CompanyIndex(
        supply_embeddings=supply_embeddings,
        demand_embeddings=demand_embeddings,
        uids=uids,
        names=names,
        metadata=metadata,
        supply_texts=supply_texts,
        uid_to_idx=uid_to_idx,
    )


# Module-level cache — load once, reuse across searches.
# Fine for CLI/chatbot; a web server would need request-scoped caching.
_cached_index: CompanyIndex | None = None
_cached_model: str | None = None


def get_index(model: str = "arctic") -> CompanyIndex:
    """Get or create the cached search index.

    Args:
        model: Embedding model name ("arctic" or "e5").

    Returns:
        Cached CompanyIndex (loads on first call).
    """
    global _cached_index, _cached_model

    if _cached_index is None or _cached_model != model:
        _cached_index = load_index(model=model)
        _cached_model = model

    return _cached_index


# ─── Metadata Filtering ─────────────────────────────────────────────────────


def _apply_single_filter(
    index: CompanyIndex, field_name: str, value: object
) -> np.ndarray:
    """Apply one ZEFIX metadata filter across all companies, return boolean mask.

    Args:
        index: The search index.
        field_name: One of the 4 ZEFIX fields (city, canton, legal_form, min_capital).
        value: The filter value (type depends on field).

    Returns:
        Boolean array of shape (N,). True = company passes this filter.
    """
    n = len(index.uids)
    mask = np.ones(n, dtype=bool)

    for i, uid in enumerate(index.uids):
        meta = index.metadata.get(uid, {})

        if field_name in ("city", "canton", "legal_form"):
            # Case-insensitive exact match
            company_val = meta.get(field_name)
            if company_val is None:
                mask[i] = False
            else:
                mask[i] = company_val.lower() == str(value).lower()

        elif field_name == "min_capital":
            # Numeric threshold: company capital >= required minimum
            company_val = meta.get("capital")
            if company_val is None:
                mask[i] = False
            else:
                mask[i] = float(company_val) >= float(value)

    return mask


def apply_metadata_filters(
    index: CompanyIndex,
    filters: dict,
    exclude_uid: str | None = None,
) -> np.ndarray:
    """Apply all metadata filters with AND logic, return boolean mask.

    A company must pass every active filter to be included.

    Args:
        index: Pre-loaded search index.
        filters: Dict from Module 2b's metadata_filters. Keys from
            METADATA_SCHEMA; None values are skipped.
        exclude_uid: UID to exclude (the buyer's own company).

    Returns:
        Boolean array of shape (N,). True = company passes all filters.
    """
    n = len(index.uids)
    mask = np.ones(n, dtype=bool)

    # Exclude the buyer's own company from results
    if exclude_uid:
        for i, uid in enumerate(index.uids):
            if uid == exclude_uid or strip_uid(uid) == strip_uid(exclude_uid):
                mask[i] = False

    # Apply each non-None filter with AND
    for field_name, value in filters.items():
        if value is None:
            continue
        field_mask = _apply_single_filter(index, field_name, value)
        mask &= field_mask

    return mask


# ─── Filter Relaxation ───────────────────────────────────────────────────────


def _relax_filters(
    index: CompanyIndex,
    filters: dict,
    exclude_uid: str | None,
    min_candidates: int = MIN_CANDIDATES_BEFORE_RELAXATION,
) -> tuple[np.ndarray, dict, list[str]]:
    """Apply filters with progressive relaxation if too few candidates remain.

    All our filters are "soft" (user preferences, not security constraints).
    When strict filters eliminate too many candidates, we progressively drop
    the least semantically relevant filter first (OptyxStack pattern).

    Args:
        index: Pre-loaded search index.
        filters: Metadata filters from Module 2b.
        exclude_uid: Buyer's UID to exclude.
        min_candidates: Minimum acceptable candidate count.

    Returns:
        Tuple of (boolean mask, active filters dict, list of warning strings).
    """
    warnings: list[str] = []

    # Clean filters: remove None values
    active_filters = {k: v for k, v in filters.items() if v is not None}

    # First pass: try all filters
    mask = apply_metadata_filters(index, active_filters, exclude_uid)
    n_candidates = int(mask.sum())

    if n_candidates >= min_candidates:
        return mask, active_filters, warnings

    # Progressive relaxation: drop least relevant filter first
    for field_name in FILTER_RELAXATION_ORDER:
        if field_name not in active_filters:
            continue

        dropped_value = active_filters.pop(field_name)
        mask = apply_metadata_filters(index, active_filters, exclude_uid)
        n_candidates = int(mask.sum())

        warnings.append(
            f"Relaxed: dropped '{field_name}' filter ({dropped_value}) "
            f"— too few candidates ({n_candidates} with, needed {min_candidates})"
        )

        if n_candidates >= min_candidates:
            return mask, active_filters, warnings

    # All filters dropped but still not enough — return whatever we have
    if n_candidates == 0:
        warnings.append("No candidates found even with all filters removed")

    return mask, active_filters, warnings


# ─── Search ──────────────────────────────────────────────────────────────────


def search(
    hyde_embedding: np.ndarray,
    metadata_filters: dict | None = None,
    query_type: str = "service_provider",
    hyde_text: str = "",
    exclude_uid: str | None = None,
    top_k: int = DEFAULT_TOP_K,
    model: str = "arctic",
) -> SearchResponse:
    """Find top-K suppliers using HyDE embedding + metadata pre-filtering.

    Pipeline:
    1. Load (or retrieve cached) search index
    2. Pre-filter by metadata (with progressive relaxation if needed)
    3. Compute cosine similarity: hyde_embedding @ filtered_supply_embeddings.T
    4. Rank by score, return top-K results

    The HyDE embedding is already in passage space (embedded via
    embed_passages, not embed_queries) — this enables document-to-document
    similarity, which is the core HyDE insight.

    Args:
        hyde_embedding: 1024-dim L2-normalized vector from Module 2b.
        metadata_filters: Filters from Module 2b (None for unfiltered search).
        query_type: Type of supplier search (for diagnostics).
        hyde_text: The generated HyDE text (for diagnostics/display).
        exclude_uid: Buyer's UID to exclude from results.
        top_k: Number of results to return.
        model: Embedding model name ("arctic" or "e5").

    Returns:
        SearchResponse with ranked results and diagnostics.
    """
    index = get_index(model)
    n_total = len(index.uids)

    # Step 1: Pre-filter by metadata
    mask, active_filters, warnings = _relax_filters(
        index, metadata_filters or {}, exclude_uid
    )
    n_candidates = int(mask.sum())

    # Step 2: Handle zero candidates
    if n_candidates == 0:
        return SearchResponse(
            results=[],
            query_type=query_type,
            n_candidates=0,
            n_total=n_total,
            filters_applied=active_filters,
            filters_relaxed=warnings,
            hyde_text=hyde_text,
        )

    # Step 3: Cosine similarity on filtered subset
    # For L2-normalized vectors, dot product = cosine similarity
    filtered_indices = np.where(mask)[0]
    filtered_embeddings = index.supply_embeddings[filtered_indices]
    scores = hyde_embedding @ filtered_embeddings.T  # shape: (n_candidates,)

    # Step 4: Top-K ranking
    k = min(top_k, len(scores))
    top_k_local = np.argsort(scores)[::-1][:k]

    # Step 5: Build results — map local indices back to global
    results: list[SearchResult] = []
    for rank, local_idx in enumerate(top_k_local, start=1):
        global_idx = filtered_indices[local_idx]
        uid = index.uids[global_idx]

        results.append(
            SearchResult(
                uid=uid,
                name=index.names[global_idx],
                score=float(scores[local_idx]),
                rank=rank,
                supply_text=index.supply_texts.get(uid, ""),
                metadata=index.metadata.get(uid, {}),
            )
        )

    return SearchResponse(
        results=results,
        query_type=query_type,
        n_candidates=n_candidates,
        n_total=n_total,
        filters_applied=active_filters,
        filters_relaxed=warnings,
        hyde_text=hyde_text,
    )


# ─── CLI Smoke Test ──────────────────────────────────────────────────────────


if __name__ == "__main__":
    from b2b_text_gen.embed import get_model as get_embed_model

    print("=" * 60)
    print("Module 3: Search Engine — Smoke Test")
    print("=" * 60)

    # 1. Load index
    print("\n--- Loading search index ---")
    idx = get_index("arctic")
    print(f"  Companies: {len(idx.uids)}")
    print(f"  Embedding dim: {idx.supply_embeddings.shape[1]}")

    # 2. Generate a test embedding (simulating HyDE output)
    print("\n--- Generating test embedding ---")
    test_query = (
        "This company specializes in precision CNC machining for industrial "
        "components. They offer turning, milling, and grinding services for "
        "metal parts used in mechanical engineering and automation. Their "
        "workshop handles both prototypes and series production with tight "
        "tolerances for steel, aluminum, and titanium workpieces."
    )
    embed_model = get_embed_model("arctic")
    test_embedding = embed_model.embed_passages([test_query])[0]
    print(f"  Test query: {test_query[:80]}...")
    print(f"  Embedding shape: {test_embedding.shape}")

    # 3. Search WITHOUT filters
    print("\n--- Search: no filters ---")
    response = search(
        hyde_embedding=test_embedding,
        query_type="service_provider",
        hyde_text=test_query,
        top_k=5,
    )
    for r in response.results:
        print(f"  #{r.rank} {r.name} (score={r.score:.3f})")
    print(f"  Candidates: {response.n_candidates}/{response.n_total}")

    # 4. Search WITH ZEFIX filters
    print("\n--- Search: with canton filter ---")
    response_filtered = search(
        hyde_embedding=test_embedding,
        metadata_filters={"canton": "SG", "legal_form": "AG"},
        query_type="service_provider",
        hyde_text=test_query,
        top_k=5,
    )
    for r in response_filtered.results:
        canton = r.metadata.get("canton", "?")
        lf = r.metadata.get("legal_form", "?")
        print(f"  #{r.rank} {r.name} (score={r.score:.3f}) canton={canton} lf={lf}")
    print(f"  Candidates: {response_filtered.n_candidates}/{response_filtered.n_total}")

    # 5. Test filter relaxation (tight ZEFIX filters)
    print("\n--- Search: tight filter (expect relaxation) ---")
    response_tight = search(
        hyde_embedding=test_embedding,
        metadata_filters={
            "city": "Zurich",
            "legal_form": "GmbH",
            "min_capital": 1000000,
        },
        query_type="service_provider",
        hyde_text=test_query,
        top_k=5,
    )
    for r in response_tight.results:
        city = r.metadata.get("city", "?")
        print(f"  #{r.rank} {r.name} (score={r.score:.3f}) city={city}")
    if response_tight.filters_relaxed:
        print("  Relaxation warnings:")
        for w in response_tight.filters_relaxed:
            print(f"    - {w}")
    print(f"  Candidates: {response_tight.n_candidates}/{response_tight.n_total}")

    print("\n" + "=" * 60)
    print("Smoke test complete.")
    print("=" * 60)
