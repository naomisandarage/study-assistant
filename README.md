# Study Assistant (RAG)

A study tool built on retrieval-augmented generation. Upload lecture slides or textbook PDFs, ask questions in plain language, and get answers grounded in the document with page-level citations. If the document doesn't contain the answer, the assistant says so instead of guessing.

**Stack:** Python, FastAPI, PostgreSQL + pgvector, sentence-transformers, Anthropic API, Docker Compose

## Features

- **PDF ingestion:** extracts text page by page and splits it into overlapping chunks that remember which pages they came from
- **Hybrid retrieval:** combines pgvector similarity search with Postgres full-text search, merged using reciprocal rank fusion (RRF)
- **Cited answers:** every claim in an answer is tagged with the page(s) it came from, e.g. `[p. 7]`
- **Grounding and refusal:** the model is instructed to answer only from the retrieved sources and to reply "I couldn't find this in the document." otherwise
- **Web UI and REST API:** a minimal single-page frontend, plus auto-generated API docs at `/docs`
- **One-command setup:** the database and API both run from Docker Compose

## How it works

```
Upload time (once per PDF)
  PDF -> extract text per page -> clean -> chunk (200 words, 40 overlap, page numbers kept)
      -> embed each chunk (all-MiniLM-L6-v2, 384 dims) -> store in Postgres (pgvector)

Question time (every question)
  question -> embed
           -> vector search (cosine distance, pgvector HNSW index)  --+
           -> keyword search (Postgres tsvector + GIN index)         --+-> RRF merge -> top-k chunks
  top-k chunks (labelled with pages) + question -> LLM -> answer with citations
```

### Design decisions

| Decision | Why |
|---|---|
| Chunks store `page_start` and `page_end` | A chunk can span a page break, so one page number is not enough to cite accurately |
| Overlapping chunks | A fixed window cuts at arbitrary points; overlap means an idea split at one edge appears whole in the neighbouring chunk |
| Hybrid search merged by rank (RRF) | Cosine distance and `ts_rank` are on different scales and point in opposite directions, so raw scores can't be added. Ranks are comparable |
| Local embedding model | Free, no API key, and the behaviour is easy to inspect and explain |
| Page labels in the prompt | The model only sees the text it is given, so the `[Source: p. 7]` labels are the only way it can cite pages |
| Prompt-level refusal | Vector search always returns nearest neighbours, even for an out-of-scope question, so the refusal has to come from the prompt (a distance cutoff would be a second safeguard) |
| Plain `def` endpoints | The database, embedding model and LLM calls are blocking, so FastAPI runs them in a thread pool instead of blocking the event loop |

## Getting started

### Prerequisites

- Docker Desktop
- An Anthropic API key from [console.anthropic.com](https://console.anthropic.com) (the API is pay-as-you-go; this project uses a small model and short prompts)

### Run with Docker Compose

```bash
# Set your key in the terminal (do not save it in a file in the repo)
# PowerShell:
$env:ANTHROPIC_API_KEY="your-key-here"
# macOS/Linux:
export ANTHROPIC_API_KEY="your-key-here"

docker compose up --build -d
```

The first build takes several minutes (PyTorch is large). Then open:

- App: http://127.0.0.1:8000
- API docs: http://127.0.0.1:8000/docs

Upload a PDF, wait for it to finish processing, and ask a question.

### Local development (optional)

The database is published on host port **5433** (not 5432) to avoid clashing with a locally installed Postgres.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
docker compose up -d db
uvicorn main:app --app-dir app --reload
```

Ingest a PDF from the command line:

```bash
python app/ingest.py lecture.pdf "Lecture 1"
```

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Web UI |
| `GET` | `/documents` | List ingested documents and chunk counts |
| `POST` | `/documents` | Upload a PDF (`title` form field + `file`) |
| `POST` | `/ask` | `{"question": "...", "k": 5}` returns the answer and the source chunks |

## Project structure

```
app/
  main.py          FastAPI endpoints
  ingest.py        PDF extraction, chunking, embedding, storage
  retrieval.py     vector, keyword and hybrid (RRF) search
  answer.py        prompt construction and LLM call
db/init.sql        schema (documents, chunks, HNSW and GIN indexes)
Dockerfile
docker-compose.yaml
```

## Limitations and next steps

- **Scanned or image-only PDFs are not supported.** Text extraction needs real text; OCR is a possible addition.
- **Table-of-contents pages add noise.** Their section and page numbers still produce low-value chunks that can appear in retrieval results. Filtering them out is planned.
- **Slide decks have little text per page,** so per-page context can be thin; grouping adjacent slides is worth testing.
- **No reranker and no distance cutoff yet.** Refusal currently depends on the model following the prompt.
- **Evaluation is in progress.** Results will be added here.
