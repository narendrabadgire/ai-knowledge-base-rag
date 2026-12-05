import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from app.config import settings
from app.ingestion import ingest_pdf
from app.retrieval import retrieve_and_rerank
from app.generation import generate_answer

app = FastAPI(title="AI Knowledge Base & Q&A API")


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


@app.post("/ingest")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    os.makedirs(settings.upload_dir, exist_ok=True)
    save_path = os.path.join(settings.upload_dir, file.filename)

    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result = ingest_pdf(save_path)
    return {"status": "indexed", **result}


@app.post("/query")
def ask_question(req: QueryRequest):
    chunks = retrieve_and_rerank(req.question, top_k=req.top_k)
    return generate_answer(req.question, chunks)