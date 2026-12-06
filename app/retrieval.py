import json
import os
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from app.ingestion import embedder, collection
from app.config import settings

reranker = CrossEncoder(settings.rerank_model)


def _load_bm25_corpus() -> list[dict]:
    if not os.path.exists(settings.bm25_corpus_path):
        return []
    with open(settings.bm25_corpus_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def retrieve_and_rerank(
    query: str,
    initial_k: int = 15,
    top_k: int = 5,
    source_filter: str | None = None,
) -> list[dict]:
    total_docs = collection.count()
    if total_docs == 0:
        return []

    # 1. Dense Vector Search (with optional file filter)
    query_vec = embedder.encode([query]).tolist()
    query_kwargs = {
        "query_embeddings": query_vec,
        "n_results": min(initial_k, total_docs),
    }
    if source_filter:
        query_kwargs["where"] = {"source": source_filter}

    dense_res = collection.query(**query_kwargs)

    dense_hits = {}
    if dense_res["ids"] and dense_res["ids"][0]:
        for rank, (cid, doc, meta) in enumerate(
            zip(dense_res["ids"][0], dense_res["documents"][0], dense_res["metadatas"][0]),
            start=1,
        ):
            dense_hits[cid] = {"id": cid, "text": doc, "metadata": meta, "dense_rank": rank}

    # 2. Sparse BM25 Keyword Search (with optional file filter)
    corpus = _load_bm25_corpus()
    if source_filter:
        corpus = [d for d in corpus if d["metadata"]["source"] == source_filter]

    bm25_hits = {}
    if corpus:
        tokenized_corpus = [doc["text"].lower().split() for doc in corpus]
        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(query.lower().split())
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:initial_k]
        for rank, idx in enumerate(top_indices, start=1):
            if scores[idx] > 0:
                doc = corpus[idx]
                bm25_hits[doc["id"]] = {**doc, "bm25_rank": rank}

    # 3. Reciprocal Rank Fusion (RRF)
    rrf_scores = {}
    candidates = {}
    k_rrf = 60

    for cid, item in dense_hits.items():
        candidates[cid] = item
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k_rrf + item["dense_rank"])

    for cid, item in bm25_hits.items():
        candidates[cid] = item
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k_rrf + item["bm25_rank"])

    merged_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:initial_k]
    merged_docs = [candidates[cid] for cid in merged_ids]

    if not merged_docs:
        return []

    # 4. Cross-Encoder Reranking
    pairs = [[query, d["text"]] for d in merged_docs]
    rerank_scores = reranker.predict(pairs)

    for doc, score in zip(merged_docs, rerank_scores):
        doc["rerank_score"] = float(score)

    return sorted(merged_docs, key=lambda d: d["rerank_score"], reverse=True)[:top_k]