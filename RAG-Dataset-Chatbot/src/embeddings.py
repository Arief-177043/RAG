"""Embedding generation with Sentence Transformers (all-MiniLM-L6-v2)."""

from __future__ import annotations

import logging
import threading
from typing import List

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
BATCH_SIZE = 64

_model_cache = {}
_model_lock = threading.Lock()


class EmbeddingError(Exception):
    """Raised when the embedding model cannot be loaded or fails."""


def get_model(model_name: str = DEFAULT_EMBEDDING_MODEL):
    """Load (and cache) the sentence-transformer model.

    The same cached instance is reused across calls so the model is only
    loaded once per process (Streamlit caches this per session too).
    """
    with _model_lock:
        if model_name in _model_cache:
            return _model_cache[model_name]
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name)
        except Exception as exc:  # pragma: no cover - depends on downloads
            raise EmbeddingError(
                f"Could not load embedding model '{model_name}': {exc}"
            ) from exc
        _model_cache[model_name] = model
        return model


def embed_texts(texts: List[str], model_name: str = DEFAULT_EMBEDDING_MODEL) -> np.ndarray:
    """Embed a list of texts in batches.

    Returns:
        A float32 matrix of shape ``(len(texts), EMBEDDING_DIMENSION)`` with
        L2-normalised rows (so inner product == cosine similarity).

    Raises:
        EmbeddingError: On empty input or model failure.
    """
    if not texts:
        raise EmbeddingError("No texts provided for embedding.")
    cleaned = [str(text).strip() if text is not None else "" for text in texts]
    if any(len(text) == 0 for text in cleaned):
        raise EmbeddingError("Text list contains an empty string; cannot embed.")
    model = get_model(model_name)
    try:
        vectors = model.encode(
            cleaned,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
    except Exception as exc:
        raise EmbeddingError(f"Embedding generation failed: {exc}") from exc
    matrix = np.ascontiguousarray(np.asarray(vectors, dtype=np.float32))
    if matrix.shape[1] != EMBEDDING_DIMENSION:
        raise EmbeddingError(
            f"Unexpected embedding dimension {matrix.shape[1]}; "
            f"expected {EMBEDDING_DIMENSION}."
        )
    return matrix


def embed_query(question: str, model_name: str = DEFAULT_EMBEDDING_MODEL) -> np.ndarray:
    """Embed a single user question, returning a 1-D normalised vector."""
    matrix = embed_texts([question], model_name)
    return matrix[0]
