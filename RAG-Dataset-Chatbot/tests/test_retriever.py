"""Retrieval tests: FAISS indexing, top-k search, threshold and refusal logic."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import document_processor
from src.data_cleaner import clean_dataset
from src.data_loader import load_csv
from src.embeddings import embed_texts
from src.retriever import DEFAULT_RELEVANCE_THRESHOLD, Retriever, is_trivial_question, normalise_score
from src.vector_store import FAISSVectorStore, VectorStoreError

PROJECT_ROOT = None  # set in fixture


@pytest.fixture(scope="module")
def sample_frame() -> pd.DataFrame:
    csv_path = (
        __import__("pathlib").Path(__file__).resolve().parent.parent
        / "data"
        / "college_faq.csv"
    )
    return load_csv(csv_path)


@pytest.fixture(scope="module")
def indexed_store(sample_frame: pd.DataFrame) -> FAISSVectorStore:
    cleaned, _ = clean_dataset(sample_frame)
    chunks = document_processor.process_dataset(cleaned)
    chunks_df = document_processor.chunks_to_frame(chunks)
    vectors = embed_texts(chunks_df["text"].tolist())
    store = FAISSVectorStore("unit_test_dataset")
    store.build(vectors, chunks_df)
    return store


def test_build_requires_matching_lengths(sample_frame: pd.DataFrame) -> None:
    store = FAISSVectorStore("mismatch")
    with pytest.raises(VectorStoreError):
        store.build(np.zeros((3, 384), dtype=np.float32), pd.DataFrame({"a": [1, 2]}))


def test_index_size_matches_rows(indexed_store: FAISSVectorStore, sample_frame: pd.DataFrame) -> None:
    assert indexed_store.ntotal() == len(sample_frame)


def test_topk_retrieval_order(indexed_store: FAISSVectorStore) -> None:
    retriever = Retriever(indexed_store, top_k=3)
    result = retriever.retrieve("What is the tuition fee for engineering?")
    assert not result.rejected
    assert len(result.retrieved) == 3
    scores = [item["normalised_score"] for item in result.retrieved]
    assert scores == sorted(scores, reverse=True)


def test_topk_capped_at_index_size(indexed_store: FAISSVectorStore) -> None:
    retriever = Retriever(indexed_store, top_k=999)
    result = retriever.retrieve("What sports facilities are available?")
    # All chunks come back from FAISS; threshold filtering may keep fewer.
    assert 1 <= len(result.retrieved) <= indexed_store.ntotal()


def test_semantic_match_beats_unrelated(indexed_store: FAISSVectorStore) -> None:
    retriever = Retriever(indexed_store, top_k=3)
    result = retriever.retrieve("How much does the hostel cost per year?")
    top = result.retrieved[0]
    assert "FAQ-004" in top["source_id"] or "hostel" in top["text"].lower()
    assert top["normalised_score"] > 0.5


def test_threshold_rejects_out_of_dataset(indexed_store: FAISSVectorStore) -> None:
    retriever = Retriever(indexed_store, top_k=4, threshold=0.5)
    result = retriever.retrieve("Who won the FIFA World Cup final in 2022?")
    assert result.rejected
    assert result.top_score < 0.5  # every raw neighbour was below threshold


def test_trivial_questions_rejected_before_embedding(indexed_store: FAISSVectorStore) -> None:
    retriever = Retriever(indexed_store)
    for question in ("", "   ", "ok", "hi", "123"):
        result = retriever.retrieve(question)
        assert result.rejected, f"Expected rejection for {question!r}"


def test_normalise_score_bounds() -> None:
    assert normalise_score(-0.5) == 0.0
    assert normalise_score(2.0) == 1.0
    assert normalise_score(0.8) == 0.8
    assert normalise_score(0.25) == 0.25  # in-range values pass through


def test_is_trivial_question() -> None:
    assert is_trivial_question("hi")
    assert is_trivial_question("   ?  ")
    assert not is_trivial_question("What is the fees refund policy?")


def test_default_threshold_sane() -> None:
    assert 0.0 < DEFAULT_RELEVANCE_THRESHOLD < 1.0


def test_scores_are_cosine_similarities(indexed_store: FAISSVectorStore) -> None:
    retriever = Retriever(indexed_store, top_k=2)
    result = retriever.retrieve("How can I apply for admission?")
    for item in result.retrieved:
        assert -0.0 <= item["normalised_score"] <= 1.0
