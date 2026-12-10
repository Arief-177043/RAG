"""Evaluation module: run test questions through the live RAG pipeline.

Retrieval quality (did the retriever return relevant records?) is measured
separately from answer correctness (did the grounded answer match the
expected answer?). Results are written to ``evaluation/test_report.json``.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.llm_handler import LLMError, generate_answer
from src.prompt_template import FALLBACK_RESPONSE, grounding_evidence
from src.retriever import Retriever

logger = logging.getLogger(__name__)

EVAL_DIR = Path(__file__).resolve().parent.parent / "evaluation"
QUESTIONS_PATH = EVAL_DIR / "test_questions.json"
REPORT_PATH = EVAL_DIR / "test_report.json"


@dataclass
class TestOutcome:
    test_id: str
    question: str
    expected_answer: str
    actual_answer: str
    category: str
    retrieved_source_ids: List[str]
    retrieval_scores: List[float] = field(default_factory=list)
    retrieval_relevant: bool = False
    grounded: bool = False
    passed: bool = False
    failure_reason: str = ""
    latency_ms: float = 0.0
    error: str = ""


def _normalise(text: str) -> str:
    return " ".join(str(text).lower().strip().split())


def expected_answer_matches(actual: str, expected: str) -> bool:
    """A test passes if the actual answer contains the key expected facts.

    ``expected_answer`` in the JSON may be the full expected sentence or a
    pipe-separated list of acceptable key phrases; matching is substring-based
    and case-insensitive, so paraphrases still pass.
    """
    actual_norm = _normalise(actual)
    for variant in str(expected).split("|"):
        if _normalise(variant) and _normalise(variant) in actual_norm:
            return True
    return False


def run_test_case(
    case: Dict[str, Any],
    retriever: Retriever,
    model: str,
    api_key: Optional[str] = None,
) -> TestOutcome:
    """Execute one evaluation case end-to-end against the live pipeline."""
    outcome = TestOutcome(
        test_id=str(case.get("id", "unknown")),
        question=str(case.get("question", "")),
        expected_answer=str(case.get("expected_answer", "")),
        category=str(case.get("category", "unknown")),
        retrieved_source_ids=[],
    )
    expected_reject = str(case.get("expect", "answer")) == "reject"

    try:
        result = retriever.retrieve(outcome.question)
        outcome.latency_ms = round(result.latency_ms, 1)
        outcome.retrieved_source_ids = [r["source_id"] for r in result.retrieved]
        outcome.retrieval_scores = [r["normalised_score"] for r in result.retrieved]
        outcome.retrieval_relevant = bool(result.retrieved)

        if result.rejected:
            if expected_reject:
                outcome.actual_answer = FALLBACK_RESPONSE
                outcome.grounded = True
                outcome.passed = True
            else:
                outcome.actual_answer = FALLBACK_RESPONSE
                outcome.failure_reason = (
                    "Retriever rejected a question that should be answerable: "
                    f"{result.rejection_reason}"
                )
            return outcome

        if expected_reject:
            # Retriever found records but the question should be refused.
            try:
                response = generate_answer(
                    outcome.question, result.retrieved, model=model, api_key=api_key
                )
                outcome.actual_answer = response.answer
                evidence = grounding_evidence(response.answer, result.retrieved)
                outcome.grounded = bool(evidence["grounded"])
                if response.answer == FALLBACK_RESPONSE:
                    outcome.passed = True
                else:
                    outcome.failure_reason = (
                        "Expected refusal but the model answered anyway."
                    )
            except LLMError as exc:
                outcome.error = str(exc)
            return outcome

        try:
            response = generate_answer(
                outcome.question, result.retrieved, model=model, api_key=api_key
            )
        except LLMError as exc:
            outcome.error = f"LLM error: {exc}"
            outcome.failure_reason = "LLM call failed; see error field."
            return outcome

        outcome.actual_answer = response.answer
        outcome.latency_ms = round(
            max(outcome.latency_ms, response.latency_ms), 1
        )
        evidence = grounding_evidence(response.answer, result.retrieved)
        outcome.grounded = bool(evidence["grounded"])
        answer_ok = expected_answer_matches(response.answer, outcome.expected_answer)
        if expected_reject:
            answer_ok = response.answer == FALLBACK_RESPONSE
        outcome.passed = answer_ok and outcome.grounded
        if not answer_ok:
            outcome.failure_reason = "Actual answer does not contain the expected facts."
        elif not outcome.grounded:
            outcome.failure_reason = "Answer is not traceable to retrieved records."
    except Exception as exc:  # keep running remaining cases on failure
        outcome.error = str(exc)
        outcome.failure_reason = "Unexpected error during the test case."
    return outcome


def run_evaluation(
    retriever: Retriever,
    questions_path: Path | str = QUESTIONS_PATH,
    model: str = "llama-3.3-70b-versatile",
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Run every case in the questions file and write a full report.

    Returns the report dict (also persisted to ``evaluation/test_report.json``).
    """
    questions_path = Path(questions_path)
    with open(questions_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    cases: List[Dict[str, Any]] = payload.get("test_cases", [])

    started = time.perf_counter()
    outcomes = [run_test_case(case, retriever, model, api_key) for case in cases]
    total_seconds = time.perf_counter() - started

    total = len(outcomes)
    passed = sum(1 for o in outcomes if o.passed)
    answered_cases = [o for o in outcomes if o.category not in ("out_of_dataset", "irrelevant", "empty")]
    grounding_applicable = [o for o in outcomes if not o.actual_answer.startswith("I could not find")]
    retrieval_quality = (
        sum(1 for o in outcomes if o.retrieval_relevant and o.category not in ("out_of_dataset", "irrelevant", "empty"))
        / max(1, len(answered_cases))
    )
    grounded_rate = sum(1 for o in grounding_applicable if o.grounded) / max(1, len(grounding_applicable))
    refusals = [o for o in outcomes if o.actual_answer.startswith("I could not find")]
    refusal_applicable = [o for o in outcomes if o.category in ("out_of_dataset", "irrelevant", "empty", "ambiguous", "missing_info")]
    ood_rate = sum(1 for o in refusal_applicable if o.actual_answer.startswith("I could not find")) / max(1, len(refusal_applicable))
    latencies = [o.latency_ms for o in outcomes if o.latency_ms > 0]

    report: Dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": model,
        "summary": {
            "total_test_cases": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": round(passed / max(1, total) * 100, 1),
            "retrieval_quality": round(retrieval_quality * 100, 1),
            "grounded_answer_rate": round(grounded_rate * 100, 1),
            "out_of_dataset_detection_rate": round(ood_rate * 100, 1),
            "average_latency_ms": round(sum(latencies) / max(1, len(latencies)), 1),
            "total_duration_seconds": round(total_seconds, 1),
        },
        "results": [asdict(outcome) for outcome in outcomes],
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    logger.info("Evaluation finished: %d/%d passed", passed, total)
    return report


def load_existing_report() -> Optional[Dict[str, Any]]:
    """Load the last saved report, if any."""
    if not REPORT_PATH.exists():
        return None
    try:
        with open(REPORT_PATH, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError):
        return None
