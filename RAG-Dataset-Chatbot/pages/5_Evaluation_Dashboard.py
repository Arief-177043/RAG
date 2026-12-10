"""Page 5: Evaluation Dashboard - run the real evaluation suite and show results."""

from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

from src.evaluation import EVAL_DIR, load_existing_report, run_evaluation
from src.llm_handler import validate_key
from ui import state
from ui.components import hero, stent_styled_metric


def render() -> None:
    s = state.get_state()
    hero("Evaluation Dashboard", "Measure retrieval quality, grounding and refusal behaviour.")

    if s["store"] is None:
        st.info("Index a dataset first on the Dataset Management page, then run the evaluation here.")
        return

    questions_path = EVAL_DIR / "test_questions.json"
    with open(questions_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    total_defined = len(payload["test_cases"])

    col_run, col_download = st.columns([1, 1])
    with col_run:
        run_clicked = st.button("Run evaluation suite", type="primary", use_container_width=True)
    with col_download:
        report = load_existing_report()
        if report:
            st.download_button(
                "Download evaluation report (JSON)",
                data=json.dumps(report, indent=2, ensure_ascii=False),
                file_name="test_report.json",
                mime="application/json",
                use_container_width=True,
            )

    if run_clicked:
        api_status = validate_key()
        if not api_status["ok"]:
            st.error(f"Cannot run evaluation: {api_status['message']}")
            return
        retriever = state.get_retriever()
        with st.spinner(f"Running {total_defined} test cases through the live pipeline..."):
            report = run_evaluation(
                retriever,
                questions_path=questions_path,
                model=s["settings"]["model"],
            )
        state.log_activity(f"Evaluation run: {report['summary']['passed']}/{report['summary']['total_test_cases']} passed")

    report = load_existing_report()
    if not report:
        st.caption("No evaluation has been run in this project yet. Press the button above.")
        return

    summary = report["summary"]
    st.subheader("Summary")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total test cases", summary["total_test_cases"])
    m2.metric("Passed", summary["passed"], delta=None)
    m3.metric("Failed", summary["failed"])
    m4.metric("Pass rate", f"{summary['pass_rate']}%")

    m5, m6, m7, m8 = st.columns(4)
    m5.metric("Retrieval quality", f"{summary['retrieval_quality']}%")
    m6.metric("Grounded answer rate", f"{summary['grounded_answer_rate']}%")
    m7.metric("Refusal detection", f"{summary['out_of_dataset_detection_rate']}%")
    m8.metric("Avg response time", f"{summary['average_latency_ms']:.0f} ms")

    results = pd.DataFrame(report["results"])
    st.subheader("Metrics by category")
    by_category = (
        results.groupby("category")
        .agg(tests=("test_id", "count"), passed=("passed", "sum"))
        .reset_index()
    )
    by_category["failed"] = by_category["tests"] - by_category["passed"]
    melted = by_category.melt(id_vars="category", value_vars=["passed", "failed"], var_name="result", value_name="count")
    chart = (
        alt.Chart(melted)
        .mark_bar()
        .encode(
            x=alt.X("category:N", sort="-y", title=None),
            y=alt.Y("count:Q", title="test cases"),
            xOffset="result:N",
            color=alt.Color("result:N", scale=alt.Scale(domain=["passed", "failed"], range=["#0A8754", "#C0392B"]), legend=None),
            tooltip=["category", "result", "count"],
        )
        .properties(height=260)
    )
    st.altair_chart(chart, use_container_width=True)

    st.subheader("Test case results")
    display = results[
        ["test_id", "category", "question", "expected_answer", "actual_answer",
         "retrieved_source_ids", "retrieval_relevant", "grounded", "passed", "latency_ms"]
    ]
    st.dataframe(display, use_container_width=True, height=430)

    failures = results[~results["passed"]]
    if not failures.empty:
        st.subheader("Failed cases")
        for _, row in failures.iterrows():
            with st.expander(f"{row['test_id']} - {row['category']}"):
                st.markdown(f"**Question:** {row['question']}")
                st.markdown(f"**Expected:** {row['expected_answer']}")
                st.markdown(f"**Actual:** {row['actual_answer']}")
                st.markdown(f"**Reason:** {row['failure_reason']}")
    else:
        st.success("All test cases passed in the latest run.")


render()
