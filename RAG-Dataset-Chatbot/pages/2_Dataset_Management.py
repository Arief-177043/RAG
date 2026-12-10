"""Page 2: Dataset Management - upload, clean, process and index datasets."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import streamlit as st

from src import data_cleaner, data_loader, document_processor
from src.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingError, embed_texts
from src.vector_store import FAISSVectorStore
from ui import state
from ui.components import hero

SAMPLE_DATASET = Path(__file__).resolve().parent.parent / "data" / "college_faq.csv"
PROCESS_STEPS = [
    "Load and validate",
    "Clean",
    "Chunk records",
    "Generate embeddings",
    "Build FAISS index",
]


def _load_upload(uploaded_file) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Validate and parse an uploaded file, returning (frame, error_message)."""
    suffix = Path(uploaded_file.name).suffix.lower()
    temp_dir = Path(__file__).resolve().parent.parent / "._uploads"
    temp_dir.mkdir(exist_ok=True)
    temp_path = temp_dir / f"current{suffix}"
    with open(temp_path, "wb") as handle:
        handle.write(uploaded_file.getbuffer())
    try:
        return data_loader.load_dataset(temp_path), None
    except data_loader.DatasetError as exc:
        return None, str(exc)
    except Exception as exc:  # malformed content safety net
        return None, f"The file could not be read: {exc}"


def _load_pending_dataset(uploaded) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    if uploaded is not None:
        return _load_upload(uploaded)
    try:
        return pd.read_csv(SAMPLE_DATASET), None
    except Exception as exc:
        return None, f"The bundled sample could not be read: {exc}"


def _process_and_index(name: str, raw_frame: pd.DataFrame) -> None:
    """Run the full indexing pipeline behind a status box, stage by stage."""
    s = state.get_state()
    started = time.perf_counter()
    cleaned = None
    chunks = None
    store = None
    report = None

    with st.status("Processing dataset...", expanded=True) as status:
        st.write(f"**1. {PROCESS_STEPS[0]}** ...")
        cleaned, report = data_cleaner.clean_dataset(raw_frame)
        if cleaned.empty:
            status.update(label="Processing failed", state="error")
            st.error("After cleaning, no usable records remain. Nothing to index.")
            return
        st.write(f"**2. {PROCESS_STEPS[1]}** done: {report.final_rows} rows kept.")

        st.write(f"**3. {PROCESS_STEPS[2]}** ...")
        chunks = document_processor.process_dataset(cleaned)
        if not chunks:
            status.update(label="Processing failed", state="error")
            st.error("No text chunks could be built from this dataset.")
            return
        chunks_df = document_processor.chunks_to_frame(chunks)
        st.write(f"Built {len(chunks)} chunks.")

        st.write(f"**4. {PROCESS_STEPS[3]}** ...")
        try:
            vectors = embed_texts(chunks_df["text"].tolist())
        except EmbeddingError as exc:
            status.update(label="Processing failed", state="error")
            st.error(f"Embedding generation failed: {exc}")
            return
        st.write(f"Generated {vectors.shape[0]} embeddings of dimension {vectors.shape[1]}.")

        st.write(f"**5. {PROCESS_STEPS[4]}** ...")
        store = FAISSVectorStore(Path(name).stem)
        store.build(vectors, chunks_df)
        store.save()
        elapsed = time.perf_counter() - started
        status.update(
            label=f"Processing complete in {elapsed:.1f}s",
            state="complete",
            expanded=False,
        )

    state.set_indexed_dataset(name, cleaned, report, store)
    state.log_activity(
        f"Processed '{name}': {report.duplicate_rows_removed} duplicates removed, "
        f"{len(chunks)} chunks indexed"
    )
    st.success(
        f"Indexed **{len(chunks)}** chunks from **{len(cleaned)}** cleaned rows. "
        "Go to the AI Chatbot page to ask questions."
    )


def render() -> None:
    s = state.get_state()
    hero("Dataset Management", "Upload, validate, clean and index your dataset.")

    left, right = st.columns([3, 2])
    with left:
        uploaded = st.file_uploader(
            "Upload a CSV or JSON dataset",
            type=["csv", "json"],
            help="Maximum 25 MB. Both formats are cleaned and indexed the same way.",
        )
        if uploaded is not None:
            st.caption(f"Uploaded: **{uploaded.name}** ({uploaded.size / 1024:.1f} KB)")
        use_sample = st.toggle(
            "Use the bundled college FAQ sample dataset (ignored when a file is uploaded)",
            value=uploaded is None,
        )

        pending: Optional[pd.DataFrame] = None
        error: Optional[str] = None
        if uploaded is not None:
            pending, error = _load_upload(uploaded)
        elif use_sample:
            pending, error = _load_pending_dataset(None)
            if pending is not None:
                st.success("Sample dataset loaded: college_faq.csv")
        if error:
            st.error(f"Upload rejected: {error}")

        if pending is not None:
            name = uploaded.name if uploaded is not None else SAMPLE_DATASET.name
            st.subheader("Dataset preview (first 10 rows)")
            st.dataframe(pending.head(10), use_container_width=True)

            stats = data_cleaner.dataset_statistics(pending)
            st.subheader("Raw dataset statistics")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Rows", stats["rows"])
            m2.metric("Columns", stats["columns"])
            m3.metric("Missing cells", f"{stats['missing_cells']} ({stats['missing_percentage']}%)")
            m4.metric("Duplicate rows", stats["duplicate_rows"])

            with st.expander("Column information"):
                col_info = pd.DataFrame(
                    {
                        "column": list(stats["per_column_missing"].keys()),
                        "missing cells": list(stats["per_column_missing"].values()),
                        "dtype": [str(pending[col].dtype) for col in pending.columns],
                    }
                )
                st.dataframe(col_info, use_container_width=True)

            st.subheader("Metadata")
            st.caption(
                f"Dataset name: {name} - File type: "
                f"{Path(name).suffix.lstrip('.').upper()} - Memory: "
                f"{stats['memory_kb']} KB - Embedding model: {DEFAULT_EMBEDDING_MODEL}"
            )

            if st.button(
                "Process and index dataset",
                type="primary",
                use_container_width=True,
                help="Clean the data, build text chunks, generate embeddings and create the FAISS index.",
            ):
                _process_and_index(name, pending)

    with right:
        st.subheader("Processing status (latest run)")
        status_items = s.get("_process_steps_done", [])
        for idx, step_name in enumerate(PROCESS_STEPS, start=1):
            done = idx <= status_items
            st.markdown(f"{'**Done**' if done else 'Waiting'} - step {idx}: {step_name}")
        if s.get("_indexed_ok"):
            st.success(
                f"**{s['dataset_name']}** is ready: "
                f"{s['indexed_records']} indexed records."
            )
        else:
            st.caption("Index a dataset to enable the chatbot.")

        st.subheader("Cleaning report (latest run)")
        report = s.get("cleaning_report")
        if report:
            st.json(report.to_dict())
        else:
            st.caption("Run the pipeline to see cleaning statistics here.")


render()
