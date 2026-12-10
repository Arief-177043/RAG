"""Page 6: Settings - retrieval and model configuration (no secrets shown)."""

from __future__ import annotations

import os

import streamlit as st

from src.llm_handler import AVAILABLE_MODELS, validate_key
from src.vector_store import DEFAULT_INDEX_DIR
from ui import state
from ui.components import hero


def render() -> None:
    s = state.get_state()
    hero("Settings", "Configure retrieval behaviour and model selection.")

    settings = s["settings"]

    left, right = st.columns(2)

    with left:
        st.subheader("Retrieval configuration")
        top_k = st.slider(
            "Top-k records retrieved",
            min_value=1, max_value=10,
            value=int(settings["top_k"]),
            help="How many dataset records are fetched from the FAISS index per question.",
        )
        threshold = st.slider(
            "Relevance threshold (cosine similarity)",
            min_value=0.0, max_value=1.0, step=0.05,
            value=float(settings["threshold"]),
            help="Records scoring below this similarity are discarded. "
                 "If nothing scores above it, the chatbot refuses to answer.",
        )
        state.update_settings(top_k=top_k, threshold=threshold)
        st.caption(
            "Changes apply immediately to new questions. Higher top-k gives the LLM "
            "more context; a higher threshold makes refusals more aggressive."
        )

        st.subheader("Embedding model")
        st.code(settings["embedding_model"], language=None)
        st.caption("Fixed to all-MiniLM-L6-v2 (384 dimensions) for both documents and questions.")

        st.subheader("Vector database")
        st.code(settings["vector_db"], language=None)
        if DEFAULT_INDEX_DIR.exists():
            files = [f.name for f in DEFAULT_INDEX_DIR.iterdir()]
            st.caption(f"Persisted artifacts in vector_db/: {', '.join(files) or 'none yet'}")
        else:
            st.caption("vector_db/ will be created when a dataset is indexed.")

    with right:
        st.subheader("LLM configuration")
        st.text_input("LLM provider", value=settings["llm_provider"], disabled=True)
        model = st.selectbox(
            "Groq model",
            AVAILABLE_MODELS,
            index=AVAILABLE_MODELS.index(settings["model"]) if settings["model"] in AVAILABLE_MODELS else 0,
            help="All models are free-tier accessible on Groq.",
        )
        state.update_settings(model=model)

        st.subheader("API configuration status")
        status = validate_key()
        if status["ok"]:
            st.success("Groq API key configured and working.")
        else:
            st.error(f"Groq API problem: {status['message']}")
        key_present = os.getenv("GROQ_API_KEY", "") not in ("", "your_groq_api_key_here")
        st.caption(
            "The key is read from the `.env` file at the project root and is "
            "**never displayed** in this app. "
            f"Key present in environment: {'yes' if key_present else 'no'}."
        )

        st.subheader("Danger zone")
        if st.button("Clear chat history", use_container_width=True):
            state.clear_chat()
            st.toast("Chat history cleared.", icon=":broom:")


render()
