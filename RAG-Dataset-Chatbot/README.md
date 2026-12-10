# RAG Intelligence – Dataset Chatbot

**Ask questions. Discover answers from your data.**

A production-style Retrieval-Augmented Generation (RAG) chatbot that answers
questions **strictly from a CSV or JSON dataset you supply**. When the dataset
does not contain the answer, the assistant refuses instead of guessing:

> "I could not find this information in the provided dataset."

---

## 1. Project overview

The application reads a tabular dataset, cleans it, converts every record into
searchable text, embeds that text with **Sentence Transformers
(all-MiniLM-L6-v2)**, stores the vectors in a **FAISS** index, and answers
questions with a **Groq** LLM using **only the retrieved records** as evidence.
A six-page **Streamlit** interface covers dataset management, chat, source
inspection, evaluation and configuration.

## 2. Problem statement

Large language models invent plausible-sounding but wrong answers when asked
about facts they do not know (hallucination). Organisations that hold their
knowledge in spreadsheets or FAQ files need question-answering that is
**verifiable** and **grounded** in their own data — with a clear refusal when
the data cannot support an answer.

## 3. Objectives

- Accept user-uploaded CSV/JSON datasets (plus a bundled sample).
- Clean data: missing values, duplicates, empty records, whitespace.
- Ground every answer in retrieved records and show those records.
- Refuse unsupported, irrelevant or out-of-dataset questions with the exact
  fallback sentence.
- Measure retrieval quality and answer correctness with a real, repeatable
  evaluation suite.
- Keep API keys secret (environment variables only).

## 4. Technology stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| Data handling | Pandas, NumPy |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`, 384-dim) |
| Vector store | FAISS (`IndexFlatIP` over normalised vectors = cosine similarity) |
| LLM | Groq API (configurable model, default `llama-3.3-70b-versatile`) |
| Frontend | Streamlit (multi-page), Altair charts |
| Config/secrets | python-dotenv (`.env`) |
| Testing | pytest |

Everything is free and open source; the Groq API key is free from
<https://console.groq.com/keys>.

## 5. System architecture

```
                 ┌──────────────────────────────────────────────┐
                 │                Streamlit UI                  │
                 │  Home · Datasets · Chat · Sources · Eval ·   │
                 │  Settings                                    │
                 └──────────────┬───────────────────────────────┘
                                │
                     ┌──────────▼──────────┐
                     │   RAG pipeline      │
                     │   (src/pipeline.py) │
                     └──────┬───────┬──────┘
                            │       │
             ┌──────────────▼─┐   ┌─▼────────────────────┐
             │ Retriever      │   │ LLM handler (Groq)   │
             │ embed question │   │ system prompt +      │
             │ FAISS search   │   │ retrieved context    │
             │ threshold gate │   │ only                 │
             └──────┬─────────┘   └──────────────────────┘
                    │
     ┌──────────────▼───────────────┐
     │ FAISS index + metadata frame │  ← built once per dataset by
     │ (vector_db/, persisted)      │    loader → cleaner → chunker
     └──────────────────────────────┘    → embeddings
```

## 6. RAG workflow

1. **Ingest** — upload CSV/JSON; validation (extension, size ≤ 25 MB, shape).
2. **Clean** — drop empty rows/columns, trim whitespace, remove duplicates
   (exact-match after normalisation), report every change.
3. **Chunk** — FAQ-shaped data keeps each question+answer pair whole; generic
   data becomes `column: value` text with long cells split on sentence
   boundaries with overlap. Source IDs and row numbers are preserved.
4. **Embed** — all-MiniLM-L6-v2, batched, L2-normalised (so inner product ==
   cosine similarity). The model is cached per process.
5. **Index** — FAISS `IndexFlatIP`; metadata is a pickled DataFrame aligned
   1:1 with vector positions; both are saved together in `vector_db/`.
6. **Retrieve** — question is embedded with the **same model**; top-k nearest
   vectors are fetched; similarities are clamped to [0, 1]; records below the
   configurable threshold are dropped. If nothing qualifies, the pipeline
   refuses **without calling the LLM**.
7. **Generate** — Groq receives the mandatory system prompt, the retrieved
   records (delimited as untrusted data), and the question. Retries with
   backoff handle rate limits; empty responses map to the fallback.
8. **Trace** — every answer keeps its source list; a token-overlap heuristic
   plus source citations flag answers that are not traceable.

## 7. Folder structure

```
RAG-Dataset-Chatbot/
├── app.py                     # Streamlit entry point (sidebar + welcome)
├── data/
│   └── college_faq.csv        # sample dataset (20 college FAQ records)
├── src/
│   ├── data_loader.py         # CSV/JSON loading + validation
│   ├── data_cleaner.py        # cleaning + statistics
│   ├── document_processor.py  # row → text chunks
│   ├── embeddings.py          # Sentence Transformers wrapper
│   ├── vector_store.py        # FAISS index + metadata sidecar
│   ├── retriever.py           # retrieval engine + threshold gate
│   ├── llm_handler.py         # Groq client, retries, errors
│   ├── prompt_template.py     # system prompt, context builder, grounding
│   ├── evaluation.py          # evaluation runner + report writer
│   └── pipeline.py            # end-to-end question → answer
├── ui/
│   ├── components.py          # shared styles/widgets
│   └── state.py               # session state
├── pages/                     # the six Streamlit pages
├── evaluation/
│   ├── test_questions.json    # 18 evaluation cases
│   └── test_report.json       # written by a real run
├── vector_db/                 # persisted FAISS index + metadata
├── screenshots/               # add your screenshots here
├── tests/                     # pytest suite
├── .env / .env.example
├── requirements.txt
└── README.md
```

## 8. Installation (Windows PowerShell)

```powershell
# 1. Get the code
git clone <your-repo-url>
cd RAG-Dataset-Chatbot

# 2. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure your API key
Copy-Item .env.example .env
notepad .env        # put your real Groq key in GROQ_API_KEY
```

If PowerShell blocks script execution, run:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

## 9. API key configuration

1. Create a free account at <https://console.groq.com/keys> and generate a key.
2. Paste it into `.env` as `GROQ_API_KEY=gsk_...` (no quotes).
3. Optionally set `GROQ_MODEL` to change the default model.
4. Never commit `.env` — it is already listed in `.gitignore`.
5. Verify the connection on the **Settings** page of the app.

The app shows only whether a key is present and working, never the key itself.

## 10. Execution

```powershell
streamlit run app.py
```

The browser opens at `http://localhost:8501`.

## 11. Uploading datasets

1. Open **Dataset Management**.
2. Either upload a `.csv`/`.json` file (≤ 25 MB) or toggle the bundled sample.
   JSON must be a list of objects (a `{"records": [...]}` wrapper also works).
3. Review the preview, statistics and per-column missing values.
4. Press **Process and index dataset**. The five pipeline stages run behind a
   status box; the FAISS index and metadata are written to `vector_db/`.
5. Uploading a different file replaces the active dataset and rebuilds the
   index automatically.

## 12. Using the chatbot

1. Open **AI Chatbot**.
2. Click a suggested question or type your own.
3. Each answer shows the source records and similarity scores underneath.
4. Unsupported questions receive the exact refusal sentence — the LLM is not
   even called when retrieval finds nothing relevant.
5. Use **New conversation** to reset, **Export chat** to download the
   transcript, and **Source Explorer** to inspect any record in detail.

## 13. Testing

```powershell
# unit + integration tests (no API key needed; one live test skips without one)
pytest tests/ -v
```

What is covered: file validation, CSV/JSON parsing, cleaning, embedding shape
and normalisation, semantic similarity ordering, top-k capping, threshold
rejection, trivial-question rejection, prompt integrity, grounding heuristics,
and a live LLM round-trip that runs only when a real key is configured.

## 14. Evaluation methodology

The suite in `evaluation/test_questions.json` contains **18 cases** across
eight categories: direct factual, paraphrased, different wording,
multiple-information, out-of-dataset, irrelevant, ambiguous/empty, and
missing-info questions.

Run it from the **Evaluation Dashboard** page (button) — it executes every
case through the **same live pipeline** the chatbot uses and writes
`evaluation/test_report.json`:

- **Retrieval quality** — did the retriever return above-threshold records for
  answerable questions? (measured separately from answer correctness)
- **Grounded answer rate** — is each answer traceable to retrieved records?
- **Refusal detection rate** — do out-of-dataset/irrelevant/empty/ambiguous
  questions receive the exact fallback?
- **Pass rate and latency** per case, with a downloadable JSON report.

No result is hard-coded; if a case fails, the dashboard shows the actual
answer and the failure reason.

## 15. Screenshots

Add your screenshots to the `screenshots/` folder and reference them here, for
example:

```
![Chat](screenshots/chatbot.png)
```

## 16. Limitations

- Exact-duplicate detection only; near-duplicate paraphrases are kept.
- Retrieval is pure dense embedding; no keyword/BM25 hybrid, so very rare
  exact identifiers (part numbers etc.) may rank oddly.
- The grounding trace is a token-overlap heuristic, not semantic entailment.
- One active dataset per session; indexes are per dataset name but the UI
  swaps between them sequentially.
- Answers inherit the knowledge cut-off and coverage of the dataset only.

## 17. Future improvements

- Hybrid retrieval (BM25 + dense) with reciprocal rank fusion.
- Cross-encoder re-ranking of retrieved chunks.
- Multi-dataset mode with per-dataset chat sessions.
- Streaming responses and token-level citations.
- Authentication and per-user conversation history in a database.
- Human-in-the-loop feedback captured per answer to grow the eval set.
