"""Dataset loading for CSV and JSON files.

Every loader returns a plain ``pandas.DataFrame`` so the cleaning stage can
treat both formats identically.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB
ALLOWED_EXTENSIONS = {".csv", ".json"}
MAX_ROWS = 100_000


class DatasetError(Exception):
    """Raised when an uploaded dataset cannot be loaded or is invalid."""


def validate_file(path: str | Path) -> Path:
    """Validate extension and size of a dataset file.

    Args:
        path: Path to the uploaded file.

    Returns:
        The validated ``Path``.

    Raises:
        DatasetError: If the extension or size is not allowed.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise DatasetError(f"File not found: {file_path.name}")
    if file_path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise DatasetError(
            f"Unsupported file type '{file_path.suffix}'. "
            "Only .csv and .json files are allowed."
        )
    size = file_path.stat().st_size
    if size == 0:
        raise DatasetError("The uploaded file is empty.")
    if size > MAX_FILE_SIZE_BYTES:
        raise DatasetError(
            f"File is too large ({size / (1024 * 1024):.1f} MB). "
            f"The maximum allowed size is {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."
        )
    return file_path


def _flatten_record(record: Dict[str, Any], parent_key: str = "") -> Dict[str, Any]:
    """Flatten one level of nested dicts/lists into readable string columns."""
    flat: Dict[str, Any] = {}
    for key, value in record.items():
        column = f"{parent_key}.{key}" if parent_key else str(key)
        if isinstance(value, dict):
            flat.update(_flatten_record(value, column))
        elif isinstance(value, list):
            flat[column] = ", ".join(str(item) for item in value)
        else:
            flat[column] = value
    return flat


def load_json(path: str | Path) -> pd.DataFrame:
    """Load a JSON file containing either a top-level list of records or a
    ``records`` key holding a list.

    Raises:
        DatasetError: If the JSON structure is not a list of objects.
    """
    file_path = Path(path)
    try:
        with open(file_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise DatasetError(f"Invalid JSON content: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise DatasetError("The file is not valid UTF-8 text.") from exc

    if isinstance(payload, dict):
        # Common convention: {"records": [...]} or {"data": [...]}
        for key in ("records", "data", "items"):
            if key in payload and isinstance(payload[key], list):
                payload = payload[key]
                break
        else:
            raise DatasetError(
                "JSON must be a list of records (or contain a 'records' list)."
            )
    if not isinstance(payload, list):
        raise DatasetError("JSON must be a list of records.")
    if not payload:
        raise DatasetError("The JSON file contains no records.")
    if not all(isinstance(item, dict) for item in payload):
        raise DatasetError("Every JSON record must be an object with named fields.")
    if len(payload) > MAX_ROWS:
        raise DatasetError(
            f"Dataset has too many rows ({len(payload)}). Maximum is {MAX_ROWS}."
        )

    flattened = [_flatten_record(record) for record in payload]
    frame = pd.DataFrame(flattened)
    # Normalise every value to string for consistent downstream text building.
    return frame.astype(object).where(frame.notna(), None)


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV file with robust encoding and malformed-row handling."""
    file_path = Path(path)
    last_error: Optional[Exception] = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            frame = pd.read_csv(
                file_path,
                encoding=encoding,
                on_bad_lines="skip",
                skip_blank_lines=True,
            )
            break
        except (UnicodeDecodeError, pd.errors.ParserError) as exc:
            last_error = exc
            frame = pd.DataFrame()
    else:
        raise DatasetError(f"Could not parse CSV file: {last_error}")

    if frame.empty:
        raise DatasetError("The CSV file contains no data rows.")
    if frame.shape[1] < 1:
        raise DatasetError("The CSV file has no columns.")
    if len(frame) > MAX_ROWS:
        raise DatasetError(
            f"Dataset has too many rows ({len(frame)}). Maximum is {MAX_ROWS}."
        )
    return frame


def load_dataset(path: str | Path, file_type: Optional[str] = None) -> pd.DataFrame:
    """Load a dataset file, dispatching on extension (or explicit type).

    Args:
        path: Path to the file.
        file_type: Optional override: ``"csv"`` or ``"json"``.

    Returns:
        Raw dataframe as loaded from disk.
    """
    file_path = validate_file(path)
    resolved_type = (file_type or file_path.suffix.lower().lstrip(".")).lower()
    if resolved_type == "csv":
        return load_csv(file_path)
    if resolved_type == "json":
        return load_json(file_path)
    raise DatasetError(f"Unsupported file type: {resolved_type}")
