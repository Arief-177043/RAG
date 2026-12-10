"""Test data loader and cleaner."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data_cleaner import clean_dataset, dataset_statistics
from src.data_loader import DatasetError, load_csv, load_dataset, load_json, validate_file


@pytest.fixture
def csv_path(tmp_path: Path) -> Path:
    path = tmp_path / "sample.csv"
    path.write_text(
        "question_id,question,answer\n"
        'FAQ-1,"What is X?","X is 42."\n'
        'FAQ-2,"What is Y?","Y is  7."\n'
        'FAQ-1,"What is X? ","X is 42. "\n'
        ',,"  "\n',
        encoding="utf-8",
    )
    return path


def test_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DatasetError):
        validate_file(tmp_path / "nope.csv")


def test_rejects_wrong_extension(tmp_path: Path) -> None:
    path = tmp_path / "file.txt"
    path.write_text("hello")
    with pytest.raises(DatasetError):
        validate_file(path)


def test_rejects_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("")
    with pytest.raises(DatasetError):
        validate_file(path)


def test_load_csv(csv_path: Path) -> None:
    frame = load_csv(csv_path)
    assert list(frame.columns) == ["question_id", "question", "answer"]
    assert len(frame) == 4


def test_load_json_list(tmp_path: Path) -> None:
    path = tmp_path / "data.json"
    path.write_text(json.dumps([{"id": 1, "text": "a"}, {"id": 2, "text": "b"}]))
    frame = load_json(path)
    assert len(frame) == 2
    assert set(frame.columns) == {"id", "text"}


def test_load_json_records_key(tmp_path: Path) -> None:
    path = tmp_path / "data.json"
    path.write_text(json.dumps({"records": [{"id": 1, "text": "a"}]}))
    assert len(load_json(path)) == 1


def test_load_json_invalid_structure(tmp_path: Path) -> None:
    path = tmp_path / "data.json"
    path.write_text('{"a": 1}')
    with pytest.raises(DatasetError):
        load_json(path)


def test_load_json_malformed(tmp_path: Path) -> None:
    path = tmp_path / "data.json"
    path.write_text("{not json")
    with pytest.raises(DatasetError):
        load_json(path)


def test_load_dataset_dispatch(csv_path: Path) -> None:
    assert isinstance(load_dataset(csv_path), pd.DataFrame)


def test_clean_removes_duplicates_and_empty_rows(csv_path: Path) -> None:
    raw = load_csv(csv_path)
    cleaned, report = clean_dataset(raw)
    assert report.empty_rows_removed == 1
    assert report.duplicate_rows_removed == 1
    assert len(cleaned) == 2
    assert report.final_rows == 2


def test_clean_normalises_whitespace() -> None:
    frame = pd.DataFrame({"a": ["  hello   world "], "b": [7]})
    cleaned, _ = clean_dataset(frame)
    assert cleaned.loc[0, "a"] == "hello world"


def test_statistics(csv_path: Path) -> None:
    raw = load_csv(csv_path)
    stats = dataset_statistics(raw)
    assert stats["rows"] == 4
    assert stats["columns"] == 3
    assert stats["missing_cells"] >= 2  # blank third row contributes empties
