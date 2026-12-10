"""FAISS vector store with a synchronized metadata sidecar.

The index (inner-product over L2-normalised vectors == cosine similarity) and
the metadata frame are persisted together under ``vector_db/`` and always
reloaded as a pair. The metadata is keyed by FAISS positional id.
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_INDEX_DIR = Path(__file__).resolve().parent.parent / "vector_db"
INDEX_SUFFIX = ".faiss"
META_SUFFIX = ".meta.pkl"


class VectorStoreError(Exception):
    """Raised when index creation, persistence or search fails."""


class FAISSVectorStore:
    """A small, explicit FAISS wrapper for one indexed dataset."""

    def __init__(
        self,
        dataset_name: str,
        index_dir: Path | str = DEFAULT_INDEX_DIR,
        metric: str = "cosine",
    ) -> None:
        self.dataset_name = dataset_name
        self.index_dir = Path(index_dir)
        self.metric = metric
        self.index = None
        self.chunks_df: Optional[pd.DataFrame] = None  # synchronized metadata

    # ---------- lifecycle ----------

    @property
    def index_path(self) -> Path:
        safe = "".join(ch if ch.isalnum() else "_" for ch in self.dataset_name)
        return self.index_dir / f"{safe}{INDEX_SUFFIX}"

    @property
    def meta_path(self) -> Path:
        return self.index_path.with_suffix(META_SUFFIX)

    def build(self, embeddings: np.ndarray, chunks_df: pd.DataFrame) -> None:
        """Create a fresh FAISS index from embeddings + chunk metadata."""
        import faiss

        if len(embeddings) != len(chunks_df):
            raise VectorStoreError(
                f"Embedding rows ({len(embeddings)}) != metadata rows ({len(chunks_df)})"
            )
        if len(embeddings) == 0:
            raise VectorStoreError("Cannot build an index with zero records.")
        embeddings = np.ascontiguousarray(embeddings.astype(np.float32))
        dimension = embeddings.shape[1]
        # Inner product on normalised vectors == cosine similarity (higher is better).
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)
        self.chunks_df = chunks_df.reset_index(drop=True)
        logger.info(
            "Built FAISS index for '%s': %d vectors of dim %d",
            self.dataset_name,
            self.index.ntotal,
            dimension,
        )

    # ---------- persistence ----------

    def save(self) -> None:
        if self.index is None or self.chunks_df is None:
            raise VectorStoreError("Nothing to save: build the index first.")
        self.index_dir.mkdir(parents=True, exist_ok=True)
        import faiss

        faiss.write_index(self.index, str(self.index_path))
        with open(self.meta_path, "wb") as handle:
            pickle.dump(self.chunks_df, handle)

    @classmethod
    def load(cls, dataset_name: str, index_dir: Path | str = DEFAULT_INDEX_DIR) -> "FAISSVectorStore":
        import faiss

        store = cls(dataset_name, index_dir)
        if not store.index_path.exists() or not store.meta_path.exists():
            raise VectorStoreError(
                f"No persisted index found for dataset '{dataset_name}'."
            )
        store.index = faiss.read_index(str(store.index_path))
        with open(store.meta_path, "rb") as handle:
            store.chunks_df = pickle.load(handle)
        if store.index.ntotal != len(store.chunks_df):
            raise VectorStoreError(
                "Index and metadata are out of sync "
                f"({store.index.ntotal} vectors vs {len(store.chunks_df)} chunks). "
                "Rebuild the index."
            )
        return store

    def exists(self) -> bool:
        return self.index_path.exists() and self.meta_path.exists()

    # ---------- search ----------

    def search(
        self, query_embedding: np.ndarray, top_k: int = 4
    ) -> List[Dict[str, Any]]:
        """Return the ``top_k`` most similar chunks for a query embedding.

        Scores are cosine similarities in ``[-1, 1]`` because vectors are
        L2-normalised and the index uses inner product.
        """
        if self.index is None or self.chunks_df is None:
            raise VectorStoreError("Index is not loaded.")
        top_k = max(1, min(int(top_k), self.index.ntotal))
        vector = np.ascontiguousarray(
            np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        )
        scores, positions = self.index.search(vector, top_k)
        results: List[Dict[str, Any]] = []
        for rank, (score, position) in enumerate(zip(scores[0], positions[0]), start=1):
            if position < 0 or position >= len(self.chunks_df):
                continue
            record = self.chunks_df.iloc[position]
            results.append(
                {
                    "rank": rank,
                    "score": float(score),  # cosine similarity, higher = better
                    "chunk_id": str(record["chunk_id"]),
                    "source_id": str(record["source_id"]),
                    "row_number": int(record["row_number"]),
                    "text": str(record["text"]),
                    "metadata": json.loads(record["metadata_json"]),
                }
            )
        return results

    def ntotal(self) -> int:
        return 0 if self.index is None else int(self.index.ntotal)
