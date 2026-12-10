"""Command-line evaluation runner.

Runs every case in evaluation/test_questions.json through the live RAG
pipeline and writes evaluation/test_report.json — the same code path the
Evaluation Dashboard page uses.

Usage:
    python run_evaluation.py                # default model
    python run_evaluation.py llama-3.1-8b-instant

Requires a valid GROQ_API_KEY in the .env file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import REPORT_PATH, run_evaluation  # noqa: E402
from src.llm_handler import DEFAULT_MODEL, validate_key  # noqa: E402
from src.pipeline import build_retriever  # noqa: E402
from src.data_loader import load_csv  # noqa: E402
from src.data_cleaner import clean_dataset  # noqa: E402
from src import document_processor  # noqa: E402
from src.embeddings import embed_texts  # noqa: E402
from src.vector_store import FAISSVectorStore  # noqa: E402

SAMPLE_DATASET = PROJECT_ROOT / "data" / "college_faq.csv"
QUESTIONS_PATH = PROJECT_ROOT / "evaluation" / "test_questions.json"


def ensure_index() -> FAISSVectorStore:
    """Load the persisted sample index or rebuild it from the sample CSV."""
    try:
        store = FAISSVectorStore.load("college_faq")
        print(f"Loaded persisted index: {store.ntotal()} records")
        return store
    except Exception:
        print("Building index from data/college_faq.csv ...")
        cleaned, _ = clean_dataset(load_csv(SAMPLE_DATASET))
        chunks = document_processor.process_dataset(cleaned)
        chunks_df = document_processor.chunks_to_frame(chunks)
        vectors = embed_texts(chunks_df["text"].tolist())
        store = FAISSVectorStore("college_faq")
        store.build(vectors, chunks_df)
        store.save()
        print(f"Indexed {store.ntotal()} records")
        return store


def main() -> int:
    api_status = validate_key()
    if not api_status["ok"]:
        print("ERROR: Groq API is not configured.")
        print(f"  {api_status['message']}")
        print("  Add your key to the .env file, then re-run this script.")
        return 1

    model = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL
    print(f"Running evaluation with model: {model}")
    store = ensure_index()
    retriever = build_retriever(store)

    report = run_evaluation(
        retriever,
        questions_path=QUESTIONS_PATH,
        model=model,
    )
    summary = report["summary"]
    print("\n=== Evaluation summary ===")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(f"\nFull report written to: {REPORT_PATH}")

    # Print a compact per-case table.
    print("\nPer-case results:")
    for result in report["results"]:
        status = "PASS" if result["passed"] else "FAIL"
        print(
            f"  [{status}] {result['test_id']} ({result['category']}): "
            f"{result['question'][:60]}"
        )
        if not result["passed"] and result["failure_reason"]:
            print(f"          reason: {result['failure_reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
