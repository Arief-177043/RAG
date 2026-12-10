"""Dataset cleaning: missing values, duplicates, empty records, text trim."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List

import pandas as pd

logger = logging.getLogger(__name__)

# Columns whose values are unlikely to help retrieval can be dropped, but we
# keep every column by default and only drop fully-empty ones.


@dataclass
class CleaningReport:
    """Statistics describing what the cleaning stage changed."""

    total_rows_received: int = 0
    columns_received: int = 0
    empty_rows_removed: int = 0
    duplicate_rows_removed: int = 0
    missing_cells_filled: int = 0
    fully_empty_columns_removed: int = 0
    final_rows: int = 0
    final_columns: int = 0
    column_names: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_rows_received": self.total_rows_received,
            "columns_received": self.columns_received,
            "empty_rows_removed": self.empty_rows_removed,
            "duplicate_rows_removed": self.duplicate_rows_removed,
            "missing_cells_filled": self.missing_cells_filled,
            "fully_empty_columns_removed": self.fully_empty_columns_removed,
            "final_rows": self.final_rows,
            "final_columns": self.final_columns,
            "column_names": self.column_names,
        }


def clean_dataset(frame: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean a raw dataframe and return it together with a report.

    Steps:
        1. Drop rows where every value is missing or empty.
        2. Drop columns where every value is missing.
        3. Trim whitespace in string cells and collapse internal newlines.
        4. Count missing cells (they stay in place; text building skips them).
        5. Remove exact duplicate rows, keeping the first occurrence.

    Returns:
        ``(clean_frame, report)``.
    """
    report = CleaningReport(
        total_rows_received=int(len(frame)),
        columns_received=int(frame.shape[1]),
    )

    cleaned = frame.copy()

    # Normalise empty-ish values ("", "  ", "nan", None) to <NA>.
    def normalise(value: Any) -> Any:
        if value is None:
            return pd.NA
        if isinstance(value, str):
            stripped = " ".join(value.split())
            return stripped if stripped else pd.NA
        if pd.isna(value):
            return pd.NA
        return value

    # pandas>=2.1: DataFrame.map applies elementwise (applymap was removed in 3.0).
    cleaned = cleaned.map(normalise)

    # 1. Remove fully empty rows.
    row_mask = ~cleaned.isna().all(axis=1)
    report.empty_rows_removed = int((~row_mask).sum())
    cleaned = cleaned[row_mask]

    # 2. Remove fully empty columns.
    empty_cols = [col for col in cleaned.columns if cleaned[col].isna().all()]
    report.fully_empty_columns_removed = len(empty_cols)
    cleaned = cleaned.drop(columns=empty_cols)

    if cleaned.empty:
        report.final_rows = 0
        report.final_columns = 0
        report.column_names = []
        return cleaned, report

    # 3/4. Missing cells count (filled with empty string for display safety).
    report.missing_cells_filled = int(cleaned.isna().sum().sum())

    # 5. Exact duplicate removal (after normalisation, so "A " == "A").
    before = len(cleaned)
    cleaned = cleaned.drop_duplicates(keep="first").reset_index(drop=True)
    report.duplicate_rows_removed = before - len(cleaned)

    cleaned = cleaned.reset_index(drop=True)
    report.final_rows = int(len(cleaned))
    report.final_columns = int(cleaned.shape[1])
    report.column_names = [str(col) for col in cleaned.columns]
    return cleaned, report


def dataset_statistics(frame: pd.DataFrame) -> Dict[str, Any]:
    """Compute descriptive statistics for display on the dashboard."""
    stats: Dict[str, Any] = {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "missing_cells": int(frame.isna().sum().sum()),
        "missing_percentage": round(float(frame.isna().sum().sum() / max(frame.size, 1)) * 100, 2),
        "duplicate_rows": int(frame.duplicated().sum()),
    }
    memory_bytes = frame.memory_usage(deep=True).sum()
    stats["memory_kb"] = round(float(memory_bytes) / 1024, 1)
    # Per-column missing counts for the info table.
    stats["per_column_missing"] = {str(col): int(frame[col].isna().sum()) for col in frame.columns}
    return stats
