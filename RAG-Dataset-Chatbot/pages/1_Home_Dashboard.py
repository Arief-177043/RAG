"""Page 1: Home dashboard with overview metrics, recent activity and navigation."""

from __future__ import annotations

import streamlit as st

from ui import state
from ui.components import hero, stent_styled_metric


def render() -> None:
    s = state.get_state()
    hero(
        "RAG Intelligence - Dataset Chatbot",
        "Ask questions. Discover answers from your data.",
    )

    st.markdown(
        """
        This application answers questions **strictly from the dataset you upload**.
        It reads your CSV or JSON file, cleans it, converts every record into
        searchable text, embeds that text with Sentence Transformers, stores the
        vectors in a FAISS index, and answers questions with a Groq LLM using
        **only the retrieved records** as evidence. When the dataset does not
        contain the answer, the assistant refuses rather than guessing.
        """
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        stent_styled_metric("Datasets indexed", s["datasets_indexed"], "metric_datasets")
    with col2:
        stent_styled_metric("Indexed records", s["indexed_records"], "metric_records")
    with col3:
        stent_styled_metric("Questions asked", s["questions_asked"], "metric_questions")
    with col4:
        avg = state.average_latency_ms()
        stent_styled_metric(
            "Avg response time", f"{avg:.0f} ms" if avg else "-", "metric_latency"
        )

    left, right = st.columns([2, 1])
    with left:
        st.subheader("Recent activity")
        if s["activity"]:
            st.markdown(
                "\n".join(f"- {item}" for item in s["activity"][:8])
            )
        else:
            st.caption(
                "No activity yet. Upload a dataset on the Dataset Management page, "
                "then start asking questions in the AI Chatbot."
            )
    with right:
        st.subheader("Quick navigation")
        st.page_link("pages/2_Dataset_Management.py", icon=":file_folder:", label="Dataset Management")
        st.page_link("pages/3_AI_Chatbot.py", icon=":speech_balloon:", label="AI Chatbot")
        st.page_link("pages/4_Source_Explorer.py", icon=":mag:", label="Source Explorer")
        st.page_link("pages/5_Evaluation_Dashboard.py", icon=":clipboard:", label="Evaluation Dashboard")
        st.page_link("pages/6_Settings.py", icon=":gear:", label="Settings")

        st.subheader("Current dataset")
        if s["dataset_name"]:
            st.success(f"**{s['dataset_name']}** is indexed and ready.")
            frame = s["dataset_frame"]
            st.caption(f"{len(frame)} rows x {frame.shape[1]} columns")
        else:
            st.info("No dataset indexed yet in this session.")
