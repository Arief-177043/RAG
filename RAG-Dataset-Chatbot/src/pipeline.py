"""End-to-end RAG pipeline that ties retrieval and generation together.

The Streamlit app and the evaluation harness both call ``answer_question``
so there is exactly one code path from question to answer.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.embeddings import DEFAULT_EMBEDDING_MODEL
from src.llm_handler import DEFAULT_MODEL, LLMError, generate_answer
from src.prompt_template import FALLBACK_RESPONSE, grounding_evidence
from src.retriever import DEFAULT_RELEVANCE_THRESHOLD, DEFAULT_TOP_K, Retriever
from src.vector_store import FAISSVectorStore

logger = logging.getLogger(__name__)


@dataclass
class PipelineAnswer:
    question: str
    answer: str
    fallback: bool
    retrieved: List[Dict[str, Any]] = field(default_factory=list)
    rejection_reason: str = ""
    grounded: bool = False
    model: str = ""
    latency_ms: float = 0.0
    retrieval_ms: float = 0.0
    error: str = ""


def answer_question(
    question: str,
    retriever: Retriever,
    model: str = DEFAULT_MODEL,
    api_key: Optional[str] = None,
) -> PipelineAnswer:
    """Run one full RAG cycle for a user question.

    Steps: relevance pre-check -> embed -> FAISS search -> threshold filter ->
    LLM call (only when relevant context exists) -> grounding trace.
    """
    started = time.perf_counter()
    result = retriever.retrieve(question)

    if result.rejected:
        return PipelineAnswer(
            question=question,
            answer=FALLBACK_RESPONSE,
            fallback=True,
            retrieved=result.retrieved,
            rejection_reason=result.rejection_reason,
            grounded=True,  # refusing is the grounded behaviour
            latency_ms=(time.perf_counter() - started) * 1000,
            retrieval_ms=result.latency_ms,
        )

    try:
        response = generate_answer(
            question, result.retrieved, model=model, api_key=api_key
        )
    except LLMError as exc:
        logger.error("LLM failure: %s", exc)
        return PipelineAnswer(
            question=question,
            answer=FALLBACK_RESPONSE,
            fallback=True,
            retrieved=result.retrieved,
            grounded=False,
            latency_ms=(time.perf_counter() - started) * 1000,
            retrieval_ms=result.latency_ms,
            error=str(exc),
        )

    evidence = grounding_evidence(response.answer, result.retrieved)
    return PipelineAnswer(
        question=question,
        answer=response.answer,
        fallback=response.fallback,
        retrieved=result.retrieved,
        grounded=bool(evidence["grounded"]),
        model=response.model,
        latency_ms=(time.perf_counter() - started) * 1000,
        retrieval_ms=result.latency_ms,
    )


def build_retriever(
    store: FAISSVectorStore,
    top_k: int = DEFAULT_TOP_K,
    threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> Retriever:
    """Convenience factory used by the UI and evaluation code."""
    return Retriever(
        store=store, top_k=top_k, threshold=threshold, embedding_model=embedding_model
    )
