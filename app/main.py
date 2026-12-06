import json
import os
import shutil
import time
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from app.config import settings
from app.db import log_query, save_feedback, get_stats
from app.ingestion import ingest_file, list_documents, delete_document
from app.retrieval import retrieve_and_rerank
from app.generation import generate_answer, rewrite_query, stream_answer

app = FastAPI(title="AI Knowledge Base & Q&A API")
ALLOWED_EXTS = {".pdf", ".docx", ".txt", ".md"}


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
    history: list[dict] = []
    source_filter: str | None = None


class FeedbackRequest(BaseModel):
    query_id: int
    feedback: int  # 1 for thumbs up, -1 for thumbs down


@app.post("/ingest")
async def upload_document(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_EXTS))}",
        )

    os.makedirs(settings.upload_dir, exist_ok=True)
    save_path = os.path.join(settings.upload_dir, file.filename)

    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result = ingest_file(save_path)
    return {"status": "indexed", **result}


@app.get("/documents")
def get_documents():
    return {"documents": list_documents()}


@app.delete("/documents/{filename}")
def remove_document(filename: str):
    res = delete_document(filename)
    file_path = os.path.join(settings.upload_dir, filename)
    if os.path.exists(file_path):
        os.remove(file_path)
    return {"status": "deleted", **res}


@app.post("/query")
def ask_question(req: QueryRequest):
    t0 = time.perf_counter()
    search_query = rewrite_query(req.question, req.history)
    chunks = retrieve_and_rerank(
        search_query,
        top_k=req.top_k,
        source_filter=req.source_filter,
    )
    result = generate_answer(search_query, chunks)
    rewritten = search_query if search_query != req.question else None
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    top_score = chunks[0]["rerank_score"] if chunks else None

    qid = log_query(req.question, rewritten, result["answer"], latency_ms, top_score)
    result["rewritten_query"] = rewritten
    result["query_id"] = qid
    result["latency_ms"] = latency_ms
    return result


@app.post("/query/stream")
def ask_question_stream(req: QueryRequest):
    t0 = time.perf_counter()
    search_query = rewrite_query(req.question, req.history)
    chunks = retrieve_and_rerank(
        search_query,
        top_k=req.top_k,
        source_filter=req.source_filter,
    )
    rewritten = search_query if search_query != req.question else None
    top_score = chunks[0]["rerank_score"] if chunks else None

    def logged_stream():
        tokens = []
        for sse_line in stream_answer(search_query, chunks, rewritten_query=rewritten):
            if '"type": "token"' in sse_line:
                payload = json.loads(sse_line[6:])
                tokens.append(payload["text"])
                yield sse_line
            elif '"type": "done"' in sse_line:
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                qid = log_query(req.question, rewritten, "".join(tokens), latency_ms, top_score)
                yield f"data: {json.dumps({'type': 'done', 'query_id': qid, 'latency_ms': latency_ms})}\n\n"
            else:
                yield sse_line

    return StreamingResponse(logged_stream(), media_type="text/event-stream")


@app.post("/feedback")
def submit_feedback(req: FeedbackRequest):
    save_feedback(req.query_id, req.feedback)
    return {"status": "saved"}


@app.get("/stats")
def read_stats():
    return get_stats()