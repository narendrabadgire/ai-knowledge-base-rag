# AI Knowledge Base & Q&A System

An advanced enterprise **Retrieval-Augmented Generation (RAG)** Q&A system built with **FastAPI**, **ChromaDB**, **BM25**, **Cross-Encoder Reranking**, **Gemini**, **SQLite**, and **Streamlit**.

## Key Features
* **Multi-Format Ingestion:** Supports `.pdf`, `.docx`, `.txt`, and `.md` files with overlapping chunking and automatic duplicate replacement.
* **Hybrid Search & Reranking:** Combines ChromaDB dense vector search and BM25 keyword search via **Reciprocal Rank Fusion (RRF)**, then reranks candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
* **Per-Document Filtering:** Scope questions to all indexed documents or filter strictly to a single selected file.
* **Conversational Query Rewriting:** Rewrites follow-up questions into standalone search queries using recent chat history.
* **Real-Time SSE Streaming:** Streams grounded answers token-by-token from FastAPI to Streamlit with inline `[source, p. page]` citations and confidence-threshold abstention.
* **SQLite Analytics & Feedback:** Logs query latency (`ms`), top reranker scores, and `👍` / `👎` user feedback in `data/analytics.db`.

## Project Structure
* `app/config.py` — Environment and model configuration (`pydantic-settings`)
* `app/ingestion.py` — Multi-format parsing, chunking, ChromaDB + BM25 indexing, list/delete management
* `app/retrieval.py` — Hybrid search (Dense + BM25 + RRF), Cross-Encoder reranking, and `source_filter`
* `app/generation.py` — Query rewriting, grounded prompting, and Gemini SSE streaming
* `app/db.py` — SQLite query logging, feedback storage, and metrics aggregation
* `app/main.py` — FastAPI REST & SSE backend (`/ingest`, `/documents`, `/query`, `/query/stream`, `/feedback`, `/stats`)
* `ui.py` — Streamlit chat interface with document management and live analytics
* `eval.py` — Retrieval hit-rate and out-of-scope abstention benchmark script

## Quickstart
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt