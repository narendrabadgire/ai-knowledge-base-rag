import json
import os
import uuid
import pymupdf
import chromadb
from docx import Document
from sentence_transformers import SentenceTransformer
from app.config import settings

os.makedirs(settings.chroma_dir, exist_ok=True)
os.makedirs(os.path.dirname(settings.bm25_corpus_path), exist_ok=True)

embedder = SentenceTransformer(settings.embed_model)
chroma_client = chromadb.PersistentClient(path=settings.chroma_dir)
collection = chroma_client.get_or_create_collection(name="knowledge_base")


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks


def extract_pages(file_path: str) -> list[tuple[int, str]]:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        doc = pymupdf.open(file_path)
        return [(i, page.get_text("text").strip()) for i, page in enumerate(doc, start=1)]
    if ext == ".docx":
        doc = Document(file_path)
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        return [(1, text)] if text else []
    if ext in {".txt", ".md"}:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read().strip()
        return [(1, text)] if text else []
    raise ValueError(f"Unsupported file type: {ext}")


def delete_document(filename: str) -> dict:
    # 1. Remove from ChromaDB
    existing = collection.get(where={"source": filename})
    deleted_count = len(existing["ids"]) if existing["ids"] else 0
    if deleted_count > 0:
        collection.delete(where={"source": filename})

    # 2. Remove from BM25 JSONL
    if os.path.exists(settings.bm25_corpus_path):
        with open(settings.bm25_corpus_path, "r", encoding="utf-8") as f:
            kept = [
                line for line in f
                if line.strip() and json.loads(line)["metadata"]["source"] != filename
            ]
        with open(settings.bm25_corpus_path, "w", encoding="utf-8") as f:
            f.writelines(kept)

    return {"filename": filename, "chunks_deleted": deleted_count}


def list_documents() -> list[dict]:
    data = collection.get(include=["metadatas"])
    counts = {}
    for meta in data.get("metadatas") or []:
        src = meta.get("source", "unknown")
        counts[src] = counts.get(src, 0) + 1
    return [{"filename": k, "chunks": v} for k, v in sorted(counts.items())]


def ingest_file(file_path: str) -> dict:
    filename = os.path.basename(file_path)
    # Replace existing chunks if this file was already indexed
    delete_document(filename)

    pages = extract_pages(file_path)
    all_chunks, all_metas, all_ids = [], [], []

    for page_num, raw_text in pages:
        if not raw_text:
            continue
        for chunk in chunk_text(raw_text, settings.chunk_size, settings.chunk_overlap):
            all_chunks.append(chunk)
            all_metas.append({"source": filename, "page": page_num})
            all_ids.append(str(uuid.uuid4()))

    if not all_chunks:
        return {"filename": filename, "chunks_added": 0}

    embeddings = embedder.encode(all_chunks).tolist()
    collection.add(
        ids=all_ids,
        documents=all_chunks,
        embeddings=embeddings,
        metadatas=all_metas,
    )

    with open(settings.bm25_corpus_path, "a", encoding="utf-8") as f:
        for cid, text, meta in zip(all_ids, all_chunks, all_metas):
            f.write(json.dumps({"id": cid, "text": text, "metadata": meta}) + "\n")

    return {"filename": filename, "chunks_added": len(all_chunks)}