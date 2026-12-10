"""Retrieval engine: question embedding -> FAISS search -> threshold filter."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.embeddings import DEFAULT_EMBEDDING_MODEL, embed_query
from src.vector_store import FAISSVectorStore, VectorStoreError

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 4
DEFAULT_RELEVANCE_THRESHOLD = 0.35

# Very short / content-free questions are rejected before any embedding call.
MIN_QUESTION_CHARS = 3
_generic_fillers = {
    "hi", "hello", "hey", "test", "ok", "okay", "thanks", "thank you",
    "yes", "no", "?", "??", "help", "tell me", "say something", "hmm",
}


class RetrieverError(Exception):
    """Raised when retrieval cannot be performed."""


@dataclass
class RetrievalResult:
    """Everything the caller needs to judge and use one retrieval."""

    question: str
    retrieved: List[Dict[str, Any]] = field(default_factory=list)
    rejected: bool = False
    rejection_reason: str = ""
    top_score: float = 0.0
    latency_ms: float = 0.0


def normalise_score(score: float) -> float:
    """Clamp a cosine similarity from FAISS IP search into [0, 1]."""
    return max(0.0, min(1.0, score))


def is_trivial_question(question: str) -> bool:
    """True for empty, too-short or filler questions like 'hi' or 'ok'."""
    text = re.sub(r"\s+", " ", str(question)).strip()
    if len(text) < MIN_QUESTION_CHARS:
        return True
    return text.lower().rstrip("!.,?") in _generic_fillers


class Retriever:
    """Dedicated retrieval module wrapping an embedded FAISS store."""

    def __init__(
        self,
        store: FAISSVectorStore,
        top_k: int = DEFAULT_TOP_K,
        threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        self.store = store
        self.top_k = max(1, int(top_k))
        self.threshold = float(threshold)
        self.embedding_model = embedding_model

    def retrieve(self, question: str) -> RetrievalResult:
        """Embed the question, search, and filter by the relevance threshold."""
        started = time.perf_counter()
        if self.store.index is None:
            raise RetrieverError("No index is loaded. Process and index a dataset first.")

        if is_trivial_question(question):
            return RetrievalResult(
                question=question,
                rejected=True,
                rejection_reason="The question is empty or too short to answer.",
                latency_ms=(time.perf_counter() - started) * 1000,
            )

        try:
            vector = embed_query(question, self.embedding_model)
        except Exception as exc:
            raise RetrieverError(f"Could not embed the question: {exc}") from exc

        raw = self.store.search(vector, top_k=self.top_k)
        if not raw:
            return RetrievalResult(
                question=question,
                rejected=True,
                rejection_reason="The index is empty.",
                latency_ms=(time.perf_counter() - started) * 1000,
            )

        for item in raw:
            item["normalised_score"] = round(normalise_score(item["score"]), 4)

        # Keep only neighbours above the threshold; require at least one
        # relevant neighbour otherwise reject outright.
        relevant = [
            item for item in raw if item["normalised_score"] >= self.threshold
        ]
        latency_ms = (time.perf_counter() - started) * 1000
        if not relevant:
            best = raw[0]["normalised_score"]
            return RetrievalResult(
                question=question,
                retrieved=raw,
                rejected=True,
                rejection_reason=(
                    f"Best similarity {best:.2f} is below the relevance "
                    f"threshold {self.threshold:.2f}."
                ),
                top_score=best,
                latency_ms=latency_ms,
            )
        return RetrievalResult(
            question=question,
            retrieved=relevant,
            top_score=relevant[0]["normalised_score"],
            latency_ms=latency_ms,
        )
