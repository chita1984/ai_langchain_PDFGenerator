# Gemini LangChain PDF Summariser

An end-to-end PDF summariser built with **LangChain** and **Google Gemini**:
upload a PDF, get a structured summary, and ask follow-up questions about the
document.

- **Summaries** via a map-reduce chain - handles long documents that exceed a
  single prompt window, with per-section progress.
- **Structured output** validated by Pydantic, not free-form text.
- **Q&A** over the same document using Gemini embeddings and an in-memory
  vector store.
- **Streamlit UI** with a live model picker populated from your own API key.
- **Phase 0 gate** (`scripts/verify_env.py`) that proves your credentials and
  toolchain work before you write any real code.

---

## Requirements

| Tool | Version | Notes |
|---|---|---|
| Python | 3.11+ | verified on 3.12.10 |
| Git | 2.x | `winget install --id Git.Git -e` |
| GitHub CLI | 2.x | `winget install --id GitHub.cli -e` |
| Gemini API key | - | free at https://aistudio.google.com/apikey |

## Setup

```powershell
# 1. virtualenv (already present in this repo, recreated here for fresh clones)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. credentials
Copy-Item .env.example .env
# then edit .env and paste your GEMINI_API_KEY

# 3. prove everything works
.\.venv\Scripts\python.exe scripts\verify_env.py
```

`verify_env.py` exits **0** only when all of these pass:

- `.env` exists and `GEMINI_API_KEY` is set
- the Gemini API answers for your key
- `GEMINI_MODEL` exists and supports `generateContent`
- a real (tiny) `generateContent` call succeeds, with retry on 429/503
- `langchain-core`, `langchain-google-genai`, `langchain-text-splitters`,
  `pypdf` and `streamlit` import cleanly
- `git` and `gh` are installed and `gh` is authenticated

Your key is only ever printed masked, e.g. `AQ.****wxyz`.

## Usage

> The app lands in Phase 4. Until then:

```powershell
# unit tests (no network, no API key needed)
.\.venv\Scripts\python.exe -m pytest
```

---

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | Toolchain, credential validation, repo bootstrap | in progress |
| 1 | PDF ingestion and text extraction | planned |
| 2 | Token-aware chunking + map-reduce summary chain | planned |
| 3 | Structured, schema-validated summaries | planned |
| 4 | Streamlit UI + RAG Q&A tab | planned |
| 5 | Retries, token budget guards, CLI, tests | planned |
| 6 | Docs, GitHub Actions CI, `v0.1.0` tag | planned |

## Project layout

```
src/pdf_summarizer/   application package (config, ingest, chunking, chains, app)
scripts/verify_env.py Phase 0 environment gate
tests/                unit tests, no live API calls
samples/              small committed PDF fixtures
```

## Security

`.env` is gitignored and must never be committed. Only `.env.example` ships.
If a key is ever exposed, revoke it at https://aistudio.google.com/apikey
immediately - assuming a key is secret is the only safe assumption.

## Licence

Not yet chosen.
