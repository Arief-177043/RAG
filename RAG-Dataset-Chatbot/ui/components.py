"""Reusable UI widgets (metrics, source cards, styled headers)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import streamlit as st

PRIMARY = "#0B5FFF"
SUCCESS = "#0A8754"
WARNING = "#B7791F"
ERROR = "#C0392B"
NEUTRAL_BG = "#F7F9FC"

CUSTOM_CSS = """
<style>
    .rag-hero {
        background: linear-gradient(135deg, #0B3B8F 0%, #0B5FFF 100%);
        color: white; padding: 2rem 2rem 1.6rem 2rem; border-radius: 16px;
        margin-bottom: 1.4rem;
    }
    .rag-hero h1 { color: white; font-weight: 700; margin: 0 0 .3rem 0; }
    .rag-hero p { color: #D6E4FF; font-size: 1.05rem; margin: 0; }
    .rag-metric-card {
        background: white; border: 1px solid #E3E8F0; border-radius: 12px;
        padding: 1rem 1.2rem; box-shadow: 0 1px 3px rgba(16, 24, 40, .06);
    }
    .rag-metric-value { font-size: 1.7rem; font-weight: 700; color: #101828; }
    .rag-metric-label { font-size: .85rem; color: #667085; }
    .rag-source-card {
        background: white; border: 1px solid #E3E8F0; border-radius: 12px;
        padding: .9rem 1.1rem; margin-bottom: .6rem;
    }
    .rag-score-pill {
        display: inline-block; padding: .15rem .6rem; border-radius: 999px;
        font-size: .78rem; font-weight: 600; color: white;
    }
    .rag-chat-user {
        background: #0B5FFF; color: white; padding: .8rem 1rem;
        border-radius: 14px 14px 4px 14px; margin: .4rem 0;
        max-width: 85%; margin-left: auto; width: fit-content;
    }
    .rag-chat-bot {
        background: #F2F5FA; color: #101828; padding: .8rem 1rem;
        border: 1px solid #E3E8F0; border-radius: 14px 14px 14px 4px;
        margin: .4rem 0; max-width: 85%;
    }
    .rag-refusal {
        border-left: 4px solid #B7791F; background: #FFF9EC;
        padding: .6rem .9rem; border-radius: 8px; margin-top: .4rem;
        color: #6B4E0A; font-size: .9rem;
    }
    div[data-testid="stFileUploaderDropzone"] { border: 2px dashed #B9C6DE; }
</style>
"""


def apply_theme() -> None:
    st.set_page_config(
        page_title="RAG Intelligence - Dataset Chatbot",
        page_icon=":bar_chart:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def hero(title: str, tagline: str) -> None:
    st.markdown(
        f'<div class="rag-hero"><h1>{title}</h1><p>{tagline}</p></div>',
        unsafe_allow_html=True,
    )


def score_color(score: float) -> str:
    if score >= 0.7:
        return SUCCESS
    if score >= 0.5:
        return WARNING
    return ERROR


def score_pill(score: float) -> str:
    return (
        f'<span class="rag-score-pill" style="background:{score_color(score)}">'
        f"{score:.0%} match</span>"
    )


def source_card(source: Dict[str, Any], show_rank: bool = True) -> None:
    score = float(source.get("normalised_score", source.get("score", 0.0)))
    rank = source.get("rank")
    header = f"Source `{source['source_id']}`"
    if show_rank and rank is not None:
        header += f" - rank #{rank}"
    with st.container(border=True):
        col1, col2 = st.columns([4, 1])
        with col1:
            st.markdown(f"**{header}**  |  row {source.get('row_number', '?')}")
        with col2:
            st.markdown(
                f'<span class="rag-score-pill" style="background:{score_color(score)};float:right">'
                f"{score:.0%} match</span>",
                unsafe_allow_html=True,
            )
        st.markdown(
            f'<div class="rag-source-card">{source["text"]}</div>',
            unsafe_allow_html=True,
        )
        meta = source.get("metadata", {})
        if meta:
            interesting = {
                k: v for k, v in meta.items()
                if k not in ("columns", "text") and v
            }
            if interesting:
                preview = "  |  ".join(
                    f"{k}: {v}" for k, v in list(interesting.items())[:5]
                )
                st.caption(f"Record metadata: {preview}")


def stent_styled_metric(label: str, value: Any, key: str) -> None:
    st.markdown(
        f'<div class="rag-metric-card" data-testid="{key}">'
        f'<div class="rag-metric-value">{value}</div>'
        f'<div class="rag-metric-label">{label}</div></div>',
        unsafe_allow_html=True,
    )
