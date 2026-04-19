"""Embedding generation with dual model support.

Supports two embedding models for B2B company text retrieval:
- intfloat/multilingual-e5-large: runs locally via SentenceTransformer
- Snowflake/snowflake-arctic-embed-l-v2.0: runs via CSCS API

Both models produce 1024-dim L2-normalized vectors.
Asymmetric retrieval: passages and queries are embedded differently.

References:
    - E5: Wang et al., "Text Embeddings by Weakly-Supervised Contrastive
      Pre-training" (arXiv:2212.03533)
    - Arctic: Snowflake Arctic Embed v2.0 (HuggingFace model card)
"""

import os
from abc import ABC, abstractmethod

import numpy as np
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Abstract base — shared interface for all embedding models
# ---------------------------------------------------------------------------


class EmbeddingModel(ABC):
    """Common interface for embedding models.

    Every model must implement two methods reflecting asymmetric retrieval:
    - embed_passages: for corpus documents (the "database" side)
    - embed_queries: for search queries (the "user intent" side)

    The distinction matters because E5 and Arctic handle prefixes differently.
    """

    name: str
    dim: int

    @abstractmethod
    def embed_passages(self, texts: list[str]) -> np.ndarray:
        """Embed document texts for the corpus side of retrieval.

        Args:
            texts: Company descriptions to store in the search index.

        Returns:
            L2-normalized array of shape (len(texts), self.dim).
        """

    @abstractmethod
    def embed_queries(self, texts: list[str]) -> np.ndarray:
        """Embed query texts for the search side of retrieval.

        Args:
            texts: User intent texts generated from the interview.

        Returns:
            L2-normalized array of shape (len(texts), self.dim).
        """


# ---------------------------------------------------------------------------
# E5 — local model via SentenceTransformer
# ---------------------------------------------------------------------------


class E5Model(EmbeddingModel):
    """intfloat/multilingual-e5-large running locally.

    Prefix rules (from the paper):
    - Passages: "passage: " prefix
    - Queries: "query: " prefix
    Pooling: mean pooling over all tokens.
    """

    name = "multilingual-e5-large"
    dim = 1024
    _MODEL_ID = "intfloat/multilingual-e5-large"

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self._MODEL_ID)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        """Embed with 'passage: ' prefix — for corpus documents."""
        prefixed = [f"passage: {t}" for t in texts]
        return self._model.encode(
            prefixed, normalize_embeddings=True, show_progress_bar=len(texts) > 10
        )

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        """Embed with 'query: ' prefix — for search queries."""
        prefixed = [f"query: {t}" for t in texts]
        return self._model.encode(
            prefixed, normalize_embeddings=True, show_progress_bar=False
        )


# ---------------------------------------------------------------------------
# Arctic v2.0 — CSCS API
# ---------------------------------------------------------------------------

# CSCS API limits (OpenAI-compatible /embeddings endpoint)
_ARCTIC_BATCH_SIZE = 32


class ArcticModel(EmbeddingModel):
    """Snowflake Arctic Embed L v2.0 via CSCS API.

    Prefix rules (from the model card):
    - Passages: NO prefix (raw text)
    - Queries: "query: " prefix
    Pooling: CLS token (handled server-side).
    """

    name = "snowflake-arctic-embed-l-v2.0"
    dim = 1024
    _MODEL_ID = "Snowflake/snowflake-arctic-embed-l-v2.0"

    def __init__(self) -> None:
        from openai import OpenAI

        self._client = OpenAI(
            base_url=os.getenv(
                "EMBEDDING_BASE_URL", "https://api.swissai.svc.cscs.ch/v1/"
            ),
            api_key=os.getenv("EMBEDDING_API_KEY", ""),
        )

    def _call_api(self, texts: list[str]) -> np.ndarray:
        """Send texts to CSCS /embeddings endpoint in batches.

        Args:
            texts: Already-prefixed (or raw) texts to embed.

        Returns:
            L2-normalized array of shape (len(texts), 1024).
        """
        all_embeddings: list[list[float]] = []

        for start in range(0, len(texts), _ARCTIC_BATCH_SIZE):
            batch = texts[start : start + _ARCTIC_BATCH_SIZE]
            response = self._client.embeddings.create(
                model=self._MODEL_ID,
                input=batch,
            )
            # API returns embeddings sorted by index
            batch_embs = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embs)

        result = np.array(all_embeddings, dtype=np.float32)

        # API already returns normalized vectors, but ensure consistency
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return result / norms

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        """Embed raw text — Arctic passages get NO prefix."""
        return self._call_api(texts)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        """Embed with 'query: ' prefix — for search queries."""
        prefixed = [f"query: {t}" for t in texts]
        return self._call_api(prefixed)


# ---------------------------------------------------------------------------
# Factory — get model by name
# ---------------------------------------------------------------------------

_MODEL_REGISTRY: dict[str, type[EmbeddingModel]] = {
    "e5": E5Model,
    "arctic": ArcticModel,
}


def get_model(name: str = "arctic") -> EmbeddingModel:
    """Create an embedding model by short name.

    Args:
        name: "e5" for local multilingual-e5-large,
              "arctic" for CSCS Arctic Embed v2.0.

    Returns:
        Initialized EmbeddingModel ready for embed_passages / embed_queries.

    Raises:
        ValueError: If name is not in the registry.
    """
    if name not in _MODEL_REGISTRY:
        valid = ", ".join(_MODEL_REGISTRY)
        raise ValueError(f"Unknown model '{name}'. Choose from: {valid}")
    return _MODEL_REGISTRY[name]()


# ---------------------------------------------------------------------------
# Similarity — shared across all models
# ---------------------------------------------------------------------------


def similarity_matrix(
    query_embeddings: np.ndarray, passage_embeddings: np.ndarray
) -> np.ndarray:
    """Compute cosine similarity between queries and passages.

    Both inputs must be L2-normalized (which embed_passages/embed_queries
    guarantee). For normalized vectors, dot product equals cosine similarity.

    Args:
        query_embeddings: (Q, dim) array from embed_queries.
        passage_embeddings: (P, dim) array from embed_passages.

    Returns:
        (Q, P) similarity matrix. Entry [i, j] = how well query i
        matches passage j.
    """
    return query_embeddings @ passage_embeddings.T
