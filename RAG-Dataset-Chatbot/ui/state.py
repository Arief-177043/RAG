"""Session state management for the Streamlit app (single small module).

Keeps the dashboard counters, chat history, retrieval settings and the
currently indexed dataset in ``st.session_state``.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import streamlit as st

from src.vector_store import FAISSVectorStore

STATE_KEY = "rag_state"

PROCESS_STEPS_TOTAL = 5  # load, clean, chunk, embed, index


DEFAULT_SETTINGS: Dict[str, Any] = {
    "top_k": 4,
    "threshold": 0.35,
    "model": "llama-3.3-70b-versatile",
    "embedding_model": "all-MiniLM-L6-v2",
    "vector_db": "FAISS (IndexFlatIP, cosine)",
    "llm_provider": "Groq",
}


def _new_state() -> Dict[str, Any]:
    return {
        "datasets_indexed": 0,
        "indexed_records": 0,
        "questions_asked": 0,
        "total_latency_ms": 0.0,
        "activity": [],            # list[str] recent events, newest first
        "dataset_name": None,      # name of the currently indexed dataset
        "dataset_frame": None,     # cleaned dataframe of the indexed dataset
        "cleaning_report": None,
        "store": None,             # FAISSVectorStore
        "retriever": None,
        "chat_history": [],        # list of {role, content, sources}
        "last_retrieved": [],      # sources of the latest answer (Source Explorer)
        "chat_tokens": 0,          # token for copy buttons re-render
        "_process_steps_done": 0,  # how many pipeline stages completed
        "settings": dict(DEFAULT_SETTINGS),
        "settings_dirty": False,
    }


def get_state() -> Dict[str, Any]:
    if STATE_KEY not in st.session_state:
        st.session_state[STATE_KEY] = _new_state()
    return st.session_state[STATE_KEY]


def log_activity(message: str) -> None:
    state = get_state()
    stamp = time.strftime("%H:%M:%S")
    state["activity"].insert(0, f"{stamp} - {message}")
    state["activity"] = state["activity"][:20]


def record_question(latency_ms: float) -> None:
    state = get_state()
    state["questions_asked"] += 1
    state["total_latency_ms"] += latency_ms


def average_latency_ms() -> float:
    state = get_state()
    if not state["questions_asked"]:
        return 0.0
    return state["total_latency_ms"] / state["questions_asked"]


def set_indexed_dataset(
    name: str, frame, report, store: FAISSVectorStore
) -> None:
    state = get_state()
    state["dataset_name"] = name
    state["dataset_frame"] = frame
    state["cleaning_report"] = report
    state["store"] = store
    state["retriever"] = None  # rebuilt with current settings on demand
    state["datasets_indexed"] += 1
    state["indexed_records"] = store.ntotal()
    state["_process_steps_done"] = len(PROCESS_STEPS_TOTAL)
    state["_indexed_ok"] = True
    log_activity(f"Indexed dataset '{name}' ({store.ntotal()} records)")


def get_retriever():
    """Build (or rebuild after settings changes) the retriever for the session."""
    state = get_state()
    if state["store"] is None:
        return None
    from src.pipeline import build_retriever

    settings = state["settings"]
    return build_retriever(
        state["store"],
        top_k=int(settings["top_k"]),
        threshold=float(settings["threshold"]),
        embedding_model=settings["embedding_model"],
    )


def update_settings(**kwargs: Any) -> None:
    state = get_state()
    for key, value in kwargs.items():
        if key in state["settings"] and state["settings"][key] != value:
            state["settings"][key] = value
            state["settings_dirty"] = True


def add_chat_message(role: str, content: str, sources: Optional[List[Dict[str, Any]]] = None) -> None:
    state = get_state()
    state["chat_history"].append(
        {"role": role, "content": content, "sources": sources or [], "time": time.strftime("%H:%M:%S")}
    )


def clear_chat() -> None:
    state = get_state()
    state["chat_history"] = []
    state["last_retrieved"] = []
