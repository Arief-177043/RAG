# Project memory

## Product intent & audience

- RAG-Dataset-Chatbot: Python (Streamlit, Sentence Transformers, FAISS, Groq API) chatbot answering strictly from user-uploaded CSV/JSON datasets.
- Built as a professional company assignment; audience includes graders/technical reviewers plus the end user, a beginner in AI app development.
- Core guarantee: answers only from retrieved context; unsupported/out-of-dataset questions return a required exact fallback message (no hallucination, no hardcoded responses).

## Brand personality & voice

- Tagline: "Ask questions. Discover answers from your data."
- Voice: professional, honest, transparent — especially about what has/hasn't been actually executed (no fabricated results).
- Explanations to the user in simple English; avoid overwhelming theory; stage-by-stage build communication.

## Visual design & UX direction

- Multi-page Streamlit app: Home Dashboard (stats: datasets, records, questions, avg response time, recent activity), Dataset Management (upload/preview/cleaning stats/processing & embedding/indexing status), AI Chatbot (chat UI, history, suggestions, clear/new conversation, copy answer, loading & error states), Source Explorer (retrieved records with IDs, similarity scores, expandable sources), Evaluation Dashboard (charts/tables for test results), Settings (provider/model/top-k/threshold; never show credentials).
- Six mandatory deliverables: dataset, code, requirements.txt, README, screenshots, test report.

## Decisions, constraints & rationale

- Stack fixed: Streamlit UI, Sentence Transformers embeddings, FAISS vector store, Groq LLM via env var (`.env`, gitignored); Windows PowerShell compatibility required.
- Modular structure mandated: `src/` modules (data_loader, data_cleaner, document_processor, embeddings, vector_store, retriever, llm_handler, prompt_template, evaluation), `evaluation/`, `tests/`, `vector_db/`.
- Evaluation suite: 18 real test questions across 10 categories; retrieval quality measured separately from answer correctness; report generated only from actual runs.
- Security: validate file extensions/content, treat retrieved docs as untrusted, prevent prompt override, no secrets in UI/logs/code.
- Code quality: PEP 8, docstrings, exception handling, no TODO stubs, no fake responses, no unnecessary deps.
- Status: build complete; 38 unit tests executed and passing. `run_evaluation.py` one-command launcher provided and verified to fail gracefully without key.
- `.env` was found missing and was recreated at `RAG-Dataset-Chatbot/.env`; the user pasted their key in chat but it was never persisted — they must re-add it (key starts with `gsk_`). Assistant may write the user-provided key into the gitignored `.env` on request, but never asks for or exposes it elsewhere.
- After key is saved, planned sequence: verify Groq connection → run full 18-question evaluation → generate `evaluation/test_report.json` → give preview. App preview works without key; chatbot answers don't.

## Open questions & assumptions

- Has the user re-saved their Groq key in `RAG-Dataset-Chatbot/.env`? `evaluation/test_report.json` must come from a real run before submission.
- Screenshots of the working app still need to be captured for deliverables.
- Assume the sample dataset is `data/college_faq.csv` (college FAQ domain).
- Assumed acceptable that bonus features (chat export, downloadable report, dataset replacement) follow mandatory scope; confirm completeness before final delivery claim.