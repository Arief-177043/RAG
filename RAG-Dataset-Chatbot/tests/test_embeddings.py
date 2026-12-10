"""Embedding generation tests (model download happens once, then is cached)."""

from __future__ import annotations

import numpy as np
import pytest

from src.embeddings import (
    EMBEDDING_DIMENSION,
    EmbeddingError,
    embed_query,
    embed_texts,
)


def test_embed_texts_shape() -> None:
    vectors = embed_texts(["What is the tuition fee?", "Hostel fees per year"])
    assert vectors.shape == (2, EMBEDDING_DIMENSION)
    assert vectors.dtype == np.float32


def test_embeddings_are_normalised() -> None:
    vectors = embed_texts(["hello world", "college admission process"])
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)


def test_similar_texts_score_higher_than_unrelated() -> None:
    anchor, similar, unrelated = embed_texts(
        [
            "What is the tuition fee per year?",
            "How much does the course cost annually?",
            "The referee blew the whistle at halftime.",
        ]
    )
    close = float(anchor @ similar)
    far = float(anchor @ unrelated)
    assert close > far
    assert close > 0.5


def test_rejects_empty_input() -> None:
    with pytest.raises(EmbeddingError):
        embed_texts([])


def test_rejects_blank_text() -> None:
    with pytest.raises(EmbeddingError):
        embed_texts(["valid text", "   "])


def test_embed_query_is_single_vector() -> None:
    vector = embed_query("How do I apply for admission?")
    assert vector.shape == (EMBEDDING_DIMENSION,)
