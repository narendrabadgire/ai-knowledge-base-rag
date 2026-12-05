from typing import Optional
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str
    openai_base_url: Optional[str] = None
    llm_model: str = "gpt-4o-mini"
    upload_dir: str = "data/uploads"
    chroma_dir: str = "data/chroma_db"
    bm25_corpus_path: str = "data/bm25_corpus.jsonl"
    embed_model: str = "all-MiniLM-L6-v2"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    chunk_size: int = 600
    chunk_overlap: int = 100

    class Config:
        env_file = ".env"


settings = Settings()