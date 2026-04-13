"""Embedding generation with a fixed local model.

Uses intfloat/multilingual-e5-large for multilingual B2B content
(German, French, English Swiss company descriptions).
Runs locally — no API cost, critical for overnight autoresearch loops.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

# Fixed model — the autoresearch loop optimizes TEXT, not the model
MODEL_NAME = "intfloat/multilingual-e5-large"

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    """Lazy-load the embedding model (singleton)."""
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed a list of texts into dense vectors.

    Args:
        texts: List of strings to embed.

    Returns:
        Numpy array of shape (len(texts), embedding_dim).
    """
    model = get_model()
    # multilingual-e5 expects "query: " or "passage: " prefix
    # We use "passage: " for all company texts (they're documents, not queries)
    prefixed = [f"passage: {t}" for t in texts]
    return model.encode(prefixed, normalize_embeddings=True, show_progress_bar=False)


def similarity_matrix(supply_embeddings: np.ndarray, demand_embeddings: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between all supply-demand pairs.

    Args:
        supply_embeddings: (N, dim) array of supply text embeddings.
        demand_embeddings: (M, dim) array of demand text embeddings.

    Returns:
        (N, M) similarity matrix. Entry [i, j] = how well supplier i
        matches customer j's demand.
    """
    # Embeddings are already normalized, so dot product = cosine similarity
    return supply_embeddings @ demand_embeddings.T
