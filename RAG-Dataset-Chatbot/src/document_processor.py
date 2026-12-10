"""Convert cleaned dataset rows into searchable text chunks for retrieval.

For FAQ-style datasets (a question column plus an answer column) the complete
question-answer pair is kept as ONE chunk so no information is lost. For
generic datasets, each row becomes a chunk and long text cells are split with
overlap so no single record exceeds the embedding-friendly size.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

MAX_CHUNK_CHARS = 1200
LONG_CELL_SPLIT_CHARS = 600
LONG_CELL_OVERLAP = 80

FAQ_ANSWER_COLUMN_HINTS = ("answer", "response", "solution", "reply")
FAQ_QUESTION_COLUMN_HINTS = ("question", "query", "q")


@dataclass
class Chunk:
    """One retrievable unit derived from a single dataset row."""

    chunk_id: str           # Stable hash-based identifier of the chunk.
    source_id: str          # Best-guess business ID from the row (e.g. FAQ-001).
    row_number: int         # 1-based row number in the cleaned dataset.
    text: str               # The searchable text.
    metadata: Dict[str, Any] = field(default_factory=dict)


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    text = " ".join(str(value).split())
    return text


def _split_long_text(text: str, max_chars: int, overlap: int) -> List[str]:
    """Split a long string on sentence boundaries, falling back to hard cuts."""
    if len(text) <= max_chars:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    parts: List[str] = []
    current = ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            parts.append(current)
        if len(sentence) <= max_chars:
            current = sentence
        else:
            # Sentence itself is too long: hard cut with overlap.
            start = 0
            while start < len(sentence):
                parts.append(sentence[start : start + max_chars])
                start += max_chars - overlap
            current = ""
    if current:
        parts.append(current)
    return parts


def detect_faq_columns(columns: List[str]) -> tuple[Optional[str], Optional[str]]:
    """Find (question_column, answer_column) if the dataset looks like an FAQ."""
    lowered = {str(col).strip().lower(): col for col in columns}
    question_col = next(
        (lowered[h] for h in FAQ_QUESTION_COLUMN_HINTS if h in lowered), None
    )
    answer_col = next(
        (lowered[h] for h in FAQ_ANSWER_COLUMN_HINTS if h in lowered), None
    )
    return question_col, answer_col


def _pick_id_column(columns: List[str]) -> Optional[str]:
    lowered = {str(col).strip().lower(): col for col in columns}
    for hint in ("id", "question_id", "record_id", "sr_no", "sno", "sl_no"):
        if hint in lowered:
            return lowered[hint]
    return None


def _source_id_for_row(row_number: int, id_column: Optional[str], row: pd.Series) -> str:
    if id_column is not None:
        value = _stringify(row.get(id_column))
        if value:
            return value
    return f"row-{row_number}"


def _long_cell_chunks(cell_text: str) -> List[str]:
    if len(cell_text) <= LONG_CELL_SPLIT_CHARS:
        return [cell_text]
    return _split_long_text(cell_text, LONG_CELL_SPLIT_CHARS, LONG_CELL_OVERLAP)


def process_dataset(frame: pd.DataFrame) -> List[Chunk]:
    """Turn every row of a cleaned dataframe into one or more ``Chunk`` objects.

    FAQ-shaped datasets keep the full question+answer in one chunk. Generic
    datasets render as ``column: value`` pairs, and very long text values are
    split with a small overlap so retrieval stays semantically focused.
    """
    if frame.empty:
        return []

    columns = [str(col) for col in frame.columns]
    question_col, answer_col = detect_faq_columns(columns)
    id_column = _pick_id_column(columns)

    chunks: List[Chunk] = []
    for idx, row in frame.iterrows():
        row_number = int(idx) + 1
        source_id = _source_id_for_row(row_number, id_column, row)
        row_metadata: Dict[str, Any] = {
            "row_number": row_number,
            "columns": columns,
        }
        for col in columns:
            row_metadata[col] = _stringify(row.get(col))

        if question_col and answer_col:
            question = _stringify(row.get(question_col))
            answer = _stringify(row.get(answer_col))
            if not question and not answer:
                continue
            header = f"Q: {question}\nA: {answer}" if question else f"A: {answer}"
            remaining = {
                col: _stringify(row.get(col))
                for col in columns
                if col not in (question_col, answer_col)
                and _stringify(row.get(col))
            }
            if remaining:
                extras = "; ".join(f"{col}: {val}" for col, val in remaining.items())
                text = f"{header}\n{extras}"
            else:
                text = header
            pieces = [text]
        else:
            pieces = []
            for col in columns:
                value = _stringify(row.get(col))
                if not value:
                    continue
                if len(value) > LONG_CELL_SPLIT_CHARS:
                    sub_parts = _long_cell_chunks(value)
                    pieces.extend(f"{col}: {part}" for part in sub_parts)
                else:
                    pieces.append(f"{col}: {value}")
            if not pieces:
                continue
            text = " | ".join(pieces)
            if len(text) <= MAX_CHUNK_CHARS:
                pieces = [text]

        running = 0
        for piece in pieces:
            running += 1
            chunk_text = piece if len(piece) <= MAX_CHUNK_CHARS else _split_long_text(
                piece, MAX_CHUNK_CHARS, 120
            )[0]
            digest = hashlib.sha1(f"{source_id}::{running}::{chunk_text}".encode("utf-8")).hexdigest()[:12]
            chunks.append(
                Chunk(
                    chunk_id=digest,
                    source_id=source_id,
                    row_number=row_number,
                    text=chunk_text,
                    metadata=dict(row_metadata),
                )
            )
    logger.info("Built %d chunks from %d rows", len(chunks), len(frame))
    return chunks


def chunks_to_frame(chunks: List[Chunk]) -> pd.DataFrame:
    """Convert chunks to a dataframe (used for persistence with the index)."""
    return pd.DataFrame(
        [
            {
                "chunk_id": chunk.chunk_id,
                "source_id": chunk.source_id,
                "row_number": chunk.row_number,
                "text": chunk.text,
                "metadata_json": json.dumps(chunk.metadata, ensure_ascii=False),
            }
            for chunk in chunks
        ]
    )
