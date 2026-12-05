import json
import os
import uuid
import fitz  # PyMuPDF
import chromadb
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


def ingest_pdf(file_path: str) -> dict:
    filename = os.path.basename(file_path)
    doc = fitz.open(file_path)

    all_chunks, all_metas, all_ids = [], [], []

    for page_num, page in enumerate(doc, start=1):
        raw_text = page.get_text("text").strip()
        if not raw_text:
            continue

        for chunk in chunk_text(raw_text, settings.chunk_size, settings.chunk_overlap):
            chunk_id = str(uuid.uuid4())
            all_chunks.append(chunk)
            all_metas.append({"source": filename, "page": page_num})
            all_ids.append(chunk_id)

    if not all_chunks:
        return {"filename": filename, "chunks_added": 0}

    # 1. Embed and save to ChromaDB (semantic search)
    embeddings = embedder.encode(all_chunks).tolist()
    collection.add(
        ids=all_ids,
        documents=all_chunks,
        embeddings=embeddings,
        metadatas=all_metas,
    )

    # 2. Append to JSONL file (keyword search)
    with open(settings.bm25_corpus_path, "a", encoding="utf-8") as f:
        for cid, text, meta in zip(all_ids, all_chunks, all_metas):
            record = {"id": cid, "text": text, "metadata": meta}
            f.write(json.dumps(record) + "\n")

    return {"filename": filename, "chunks_added": len(all_chunks)}