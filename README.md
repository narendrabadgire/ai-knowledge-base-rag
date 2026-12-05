# AI Knowledge Base & Q&A System

An enterprise RAG (Retrieval-Augmented Generation) Q&A system built with **FastAPI**, **ChromaDB**, **BM25**, **Cross-Encoder Reranking**, and **Gemini**, featuring strict inline source citations and out-of-scope abstention.

## Architecture
1. **Ingestion (`app/ingestion.py`):** Extracts PDF text page-by-page with PyMuPDF, chunks with overlap, stores dense embeddings in ChromaDB, and indexes raw text for BM25.
2. **Hybrid Retrieval & Reranking (`app/retrieval.py`):** Combines ChromaDB vector search + BM25 keyword search via Reciprocal Rank Fusion (RRF), then reranks top candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
3. **Grounded Generation (`app/generation.py`):** Synthesizes answers strictly from retrieved context with `[source, p. page]` citations and confidence-threshold abstention.

## Quickstart
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt