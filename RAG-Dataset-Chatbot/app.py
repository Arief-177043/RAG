"""RAG Intelligence - Dataset Chatbot.

Streamlit entry point. The Home dashboard lives in pages/1_Home_Dashboard.py;
this file defines the navigation shell so the multi-page app has a stable
entry point and a shared sidebar.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from ui import state
from ui.components import apply_theme, hero

apply_theme()
state.get_state()

st.markdown(
    """
    <style>
        [data-testid="stSidebar"] { background: #0B1F44; }
        [data-testid="stSidebar"] * { color: #D6E4FF; }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## RAG Intelligence")
    st.caption("Dataset-grounded answers, never guesses.")
    st.divider()
    st.page_link("pages/1_Home_Dashboard.py", icon=":house:", label="Home Dashboard")
    st.page_link("pages/2_Dataset_Management.py", icon=":file_folder:", label="Dataset Management")
    st.page_link("pages/3_AI_Chatbot.py", icon=":speech_balloon:", label="AI Chatbot")
    st.page_link("pages/4_Source_Explorer.py", icon=":mag:", label="Source Explorer")
    st.page_link("pages/5_Evaluation_Dashboard.py", icon=":clipboard:", label="Evaluation Dashboard")
    st.page_link("pages/6_Settings.py", icon=":gear:", label="Settings")
    st.divider()
    s = state.get_state()
    if s["dataset_name"]:
        st.caption(f"Dataset: **{s['dataset_name']}**\n\n{s['indexed_records']} indexed records")
    else:
        st.caption("No dataset indexed yet.")

hero(
    "RAG Intelligence - Dataset Chatbot",
    "Ask questions. Discover answers from your data.",
)

st.markdown(
    """
    ### Welcome

    This application answers questions **strictly from the dataset you upload** —
    never from the language model's general knowledge. Use the sidebar (or the
    buttons below) to get started:

    1. **Dataset Management** - upload a CSV/JSON file or load the bundled
       college FAQ sample, review cleaning statistics, and press
       **Process and index dataset**.
    2. **AI Chatbot** - ask questions; every answer is grounded in retrieved
       records, and unsupported questions get an honest refusal.
    3. **Source Explorer** - see exactly which records backed each answer,
       with similarity scores.
    4. **Evaluation Dashboard** - run the built-in test suite against the live
       pipeline and download the JSON report.
    5. **Settings** - tune top-k, the relevance threshold and the Groq model.
    """
)

c1, c2 = st.columns(2)
with c1:
    st.page_link("pages/2_Dataset_Management.py", icon=":file_folder:", label="Upload a dataset")
with c2:
    st.page_link("pages/3_AI_Chatbot.py", icon=":speech_balloon:", label="Open the chatbot")
