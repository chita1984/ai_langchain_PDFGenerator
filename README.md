# 📄 PDF AI Summarizer — LangChain + Google Gemini

[![CI](https://github.com/chita1984/ai_langchain_PDFGenerator/actions/workflows/ci.yml/badge.svg)](https://github.com/chita1984/ai_langchain_PDFGenerator/actions/workflows/ci.yml)
[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=chita1984/ai_langchain_PDFGenerator&branch=main&mainModule=streamlit_app.py)

A Streamlit app that summarizes PDF documents with **Google Gemini** through
**LangChain**. Upload a PDF, pick a summary style, and get a summary, a structure
analysis and optional key quotes. Long documents are handled with a map-reduce
chain: every token-bounded chunk is summarized, then the chunk summaries are
merged into one cohesive result.

**Live app:** [Open the PDF AI Summarizer](https://ailangchainpdfgenerator-fj6opdby9vsnpjhxcxyycy.streamlit.app/)

Inspired by [niti007/pdfsummarizer-gemini](https://github.com/niti007/pdfsummarizer-gemini),
with an added Phase 0 environment gate, offline tests and CI.

## Features

- Extracts and cleans text from a PDF, then splits it into token-limited chunks
- Summarizes each chunk concurrently, then combines them (map → reduce)
- Four summary styles:
  - **brief** — 2–3 sentence overview
  - **detailed** — key points, arguments and conclusions
  - **bullet points** — scannable list
  - **executive** — business-focused insights and recommendations
- Optional document structure analysis and key quote extraction
- Exports the report as text plus per-chunk statistics as CSV
- Model picker populated with verified Gemini models
- Phase 0 verification script for the API key, model and GitHub login

## Requirements

| Tool | Version | Notes |
|---|---|---|
| Python | 3.10+ | verified on 3.12.10 |
| Git | 2.x | |
| GitHub CLI (optional) | 2.x | only needed for `verify_env.py` |
| Gemini API key | — | free at https://aistudio.google.com/apikey |

## Setup

```powershell
# 1. create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. install dependencies
python -m pip install --upgrade pip
pip install -r requirements-dev.txt

# 3. credentials
Copy-Item .env.example .env
# edit .env and paste your key into GEMINI_API_KEY

# 4. prove everything works (Phase 0 gate)
python scripts\verify_env.py
```

`verify_env.py` checks that `.env` exists, the key is present and complete, the
configured model supports `generateContent`, a real Gemini call succeeds, the
required packages import, and `git`/`gh` are available and authenticated. The
key is only ever printed masked (`AQ.***…wxyz`).

## Run

```powershell
streamlit run app.py
```

Open http://localhost:8501, upload a PDF, choose settings in the sidebar and
press **Process PDF**.

### Live smoke test

Runs the full pipeline once on a generated sample PDF (no upload needed):

```powershell
python scripts\smoke_live.py
```

## Tests

The test suite is offline — no API key or network required:

```powershell
pytest
ruff check .
```

## Project structure

```
app.py               Streamlit UI (settings, upload, results, downloads)
streamlit_app.py     Streamlit Cloud entry point (delegates to app.py)
pdf_processor.py     PDF text extraction, cleaning, token counting, chunking
summarizer.py        Gemini calls: chunk summaries, combine, analysis, quotes
prompts.py           All ChatPromptTemplates and summary styles
utils.py             Display, export, statistics and API-key helpers
scripts/
  verify_env.py      Phase 0 environment and credential gate
  smoke_live.py      Live end-to-end smoke test
  sample_pdf.py      Tiny in-memory PDF generator (used by smoke test/tests)
tests/               Offline pytest suite
.env.example         Environment variable template
```

## How it works

```
PDF → extract text → clean → chunk by tokens
                                  │
                  ┌───────────────┼───────────────┐
                  ▼               ▼               ▼
             summary 1       summary 2   ...  summary N      (map)
                  └───────────────┼───────────────┘
                                  ▼
                        combine → final summary             (reduce)
```

## Prompt templates

All prompts live in `prompts.py` as LangChain `ChatPromptTemplate`s (system +
human message):

- `STYLES` — dict mapping each summary type to its instruction text (injected as `{style}`)
- `_template(human)` — builds a template from the shared system message plus a human message
- `CHUNK_SUMMARY` — per-chunk summary prompt (`{style}`, `{text}`)
- `COMBINE` — merges chunk summaries into the final summary
- `ANALYSIS` — document structure analysis
- `QUOTES` — key quote extraction

To add a style, add an entry to `STYLES` and its name to the **Summary Type**
options in `app.py`.

## Configuration

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | — | required Google AI Studio key |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | default model; also selectable in the sidebar |

## Troubleshooting

- **“No extractable text”** — the PDF is probably scanned images. Run OCR first
  (e.g. with `ocrmypdf`) and upload the result.
- **429 / rate limit errors** — wait a minute and retry, use a smaller document,
  or switch to another model in the sidebar.
- **Model not available / 404** — set `GEMINI_MODEL` in `.env`, or pick a model
  your key can access.
- **API key not found** — make sure `.env` exists next to `app.py` and contains
  `GEMINI_API_KEY`.
- **`tiktoken` download error** — the tokenizer is fetched once and cached; make
  sure the machine can reach the internet the first time it runs.

## Deploy to Streamlit Community Cloud

This repository is already connected to Streamlit Community Cloud. The existing
app uses `streamlit_app.py` as its main file, so every push to `main`
redeploys the live app above.

To create a separate deployment:

1. Push this repository to GitHub.
2. Create a new app at https://share.streamlit.io pointing at `app.py` (or
   `streamlit_app.py`).
3. In **App settings → Secrets**, add (the app reads these from either the
   environment or `st.secrets`):

```toml
GEMINI_API_KEY = "your_key_here"
GEMINI_MODEL = "gemini-3.1-flash-lite"
```

Never commit `.env`; it is ignored by `.gitignore`.

## License

MIT — use it, fork it, improve it.
