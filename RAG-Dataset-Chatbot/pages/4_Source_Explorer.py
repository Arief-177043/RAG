"""Page 4: Source Explorer - inspect the records behind the latest answer."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui import state
from ui.components import hero, source_card, score_color


def render() -> None:
    s = state.get_state()
    hero("Source Explorer", "Inspect the dataset records that support each answer.")

    if s["store"] is None:
        st.info("Index a dataset first on the Dataset Management page.")
        return

    retrieved = s.get("last_retrieved", [])
    if not retrieved:
        st.warning(
            "No retrieval yet. Ask a question in the AI Chatbot, then come back "
            "here to see exactly which records were used."
        )
        return

    st.subheader(f"Records retrieved for the latest question ({len(retrieved)})")
    for source in retrieved:
        score = float(source["normalised_score"])
        with st.expander(
            f"{source['source_id']} - rank #{source['rank']} - {score:.0%} match",
            expanded=source["rank"] == 1,
        ):
            source_card(source, show_rank=False)
            # Similarity meter: a full-width bar of the fixed 0-100% scale.
            filled = int(round(score * 20))
            empty = 20 - filled
            bar = f"{'█' * max(filled, 0)}{'░' * max(empty, 0)}"
            st.markdown(
                f"`{bar}`  **{score:.2f}** cosine similarity "
                f"({'highly relevant' if score >= 0.7 else 'relevant' if score >= 0.5 else 'low relevance'})"
            )

    st.subheader("Browse the full indexed dataset")
    chunks_df: pd.DataFrame = s["store"].chunks_df
    st.dataframe(
        chunks_df[["source_id", "row_number", "text"]],
        use_container_width=True,
        height=320,
    )


render()
