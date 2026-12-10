"""Page 3: AI Chatbot - the live RAG chat interface."""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional

import streamlit as st

from src.llm_handler import validate_key
from src.pipeline import PipelineAnswer, answer_question
from ui import state
from ui.components import hero

SUGGESTED_QUESTIONS = [
    "What courses does the college offer?",
    "How much is the tuition fee per year?",
    "Are scholarships available?",
    "What is the placement percentage and average package?",
    "What are the hostel fees?",
    "Which companies visit the campus for placements?",
]


def _sources_caption(sources: List[Dict[str, Any]]) -> str:
    return ", ".join(
        f"`{src['source_id']}` ({src['normalised_score']:.0%})" for src in sources
    )


def _render_message(message: Dict[str, Any], token: int) -> None:
    """Render one stored chat message with its sources and export actions."""
    if message["role"] == "user":
        st.markdown(
            f'<div class="rag-chat-user">{html.escape(message["content"])}</div>',
            unsafe_allow_html=True,
        )
        return

    st.markdown(
        f'<div class="rag-chat-bot">'
        f'{html.escape(message["content"]).replace(chr(10), "<br>")}</div>',
        unsafe_allow_html=True,
    )
    if message.get("sources"):
        st.caption(f"Sources: {_sources_caption(message['sources'])}")
    with st.expander("Answer actions"):
        st.text_area(
            "Copy the answer from here",
            value=message["content"],
            height=120,
            key=f"copy-{token}",
        )
        st.download_button(
            "Download this answer",
            data=message["content"],
            file_name=f"answer_{token + 1}.txt",
            mime="text/plain",
            key=f"dl-{token}",
        )


def _chat_export(history: List[Dict[str, Any]]) -> str:
    lines = ["RAG Intelligence - Chat Export", "=" * 40, ""]
    for message in history:
        who = "You" if message["role"] == "user" else "Assistant"
        lines.append(f"[{message.get('time', '')}] {who}:")
        lines.append(message["content"])
        if message.get("sources"):
            lines.append(f"Sources: {_sources_caption(message['sources'])}")
        lines.append("")
    return "\n".join(lines)


def _ask(question: str, retriever, model: str) -> None:
    """Run one RAG cycle, store both messages, and refresh the page."""
    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        with st.spinner("Searching the dataset and generating an answer..."):
            result: PipelineAnswer = answer_question(question, retriever, model=model)
    state.record_question(result.latency_ms)
    state.add_chat_message("user", question)
    state.add_chat_message("assistant", result.answer, result.retrieved)
    state.get_state()["last_retrieved"] = result.retrieved
    if result.error:
        st.error(f"The language model could not be reached: {result.error}")
        st.info("The refusal response was shown instead. Check your API key on the Settings page.")
    st.rerun()


def render() -> None:
    s = state.get_state()
    hero("AI Chatbot", "Ask questions. Discover answers from your data.")

    if s["store"] is None:
        st.warning(
            "No dataset is indexed yet. Open **Dataset Management**, upload a "
            "CSV/JSON file (or load the bundled sample), and press "
            "**Process and index dataset**."
        )
        return

    retriever = state.get_retriever()
    api_status = validate_key()
    if not api_status["ok"]:
        st.error(f"Groq API problem: {api_status['message']}")
        st.info(
            "Add your free Groq API key to the `.env` file "
            "(copy `.env.example` if you have not already). The chatbot needs it "
            "to generate answers."
        )

    actions_col, export_col, _ = st.columns([1, 1, 2])
    with actions_col:
        if st.button("New conversation", use_container_width=True):
            state.clear_chat()
            st.rerun()
    with export_col:
        if s["chat_history"]:
            st.download_button(
                "Export chat",
                data=_chat_export(s["chat_history"]),
                file_name="chat_export.txt",
                mime="text/plain",
                use_container_width=True,
            )

    st.caption(
        f"Answering from **{s['dataset_name']}** - top-k "
        f"{s['settings']['top_k']}, relevance threshold "
        f"{s['settings']['threshold']:.2f}"
    )

    for idx, message in enumerate(s["chat_history"]):
        _render_message(message, idx)

    suggested = st.pills(
        "Suggested questions",
        SUGGESTED_QUESTIONS,
        selection_mode="single",
        label_visibility="collapsed",
    )

    user_input = st.chat_input("Type your question about the dataset...")
    question: Optional[str] = user_input or suggested
    if question:
        _ask(question, retriever, s["settings"]["model"])


render()
