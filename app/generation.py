import json
from google import genai
from google.genai import types
from app.config import settings

client = genai.Client(api_key=settings.openai_api_key)

SYSTEM_PROMPT = """You are an enterprise knowledge base assistant.
Answer the user's question using ONLY the provided context snippets.
Every factual claim MUST include an inline citation in the format [source, p. page].
If the context does not contain enough information to answer, reply:
"I don't have enough information in the knowledge base to answer that."
"""


def generate_answer(query: str, chunks: list[dict], min_score: float = -2.0) -> dict:
    if not chunks or chunks[0]["rerank_score"] < min_score:
        return {
            "answer": "I don't have enough information in the knowledge base to answer that.",
            "citations": [],
        }

    context_blocks = []
    for i, c in enumerate(chunks, start=1):
        src = c["metadata"]["source"]
        pg = c["metadata"]["page"]
        context_blocks.append(f"[Source: {src}, p. {pg}]:\n{c['text']}")

    context_str = "\n\n".join(context_blocks)

    response = client.models.generate_content(
        model=settings.llm_model,
        contents=f"Context:\n{context_str}\n\nQuestion: {query}",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,
        ),
    )

    return {
        "answer": response.text,
        "citations": [
            {
                "source": c["metadata"]["source"],
                "page": c["metadata"]["page"],
                "score": round(c["rerank_score"], 3),
                "snippet": c["text"][:200] + "...",
            }
            for c in chunks
        ],
    }
def rewrite_query(question: str, history: list[dict]) -> str:
    if not history:
        return question

    recent = "\n".join(f"{m['role']}: {m['content']}" for m in history[-4:])
    prompt = (
        "Rewrite the follow-up question into a standalone search query using the chat history. "
        "If it is already standalone, return it unchanged. Return ONLY the query text.\n\n"
        f"Chat history:\n{recent}\n\nFollow-up question: {question}"
    )
    res = client.models.generate_content(
        model=settings.llm_model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.0),
    )
    return (res.text or question).strip()
def stream_answer(
    query: str,
    chunks: list[dict],
    rewritten_query: str | None = None,
    min_score: float = -2.0,
):
    citations = [
        {
            "source": c["metadata"]["source"],
            "page": c["metadata"]["page"],
            "score": round(c["rerank_score"], 3),
            "snippet": c["text"][:200] + "...",
        }
        for c in chunks
    ]

    if not chunks or chunks[0]["rerank_score"] < min_score:
        yield f"data: {json.dumps({'type': 'meta', 'citations': [], 'rewritten_query': rewritten_query})}\n\n"
        yield f"data: {json.dumps({'type': 'token', 'text': 'I do not have enough information in the knowledge base to answer that.'})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"
        return

    # 1. Send citations and rewritten query first
    yield f"data: {json.dumps({'type': 'meta', 'citations': citations, 'rewritten_query': rewritten_query})}\n\n"

    context_blocks = [
        f"[Source: {c['metadata']['source']}, p. {c['metadata']['page']}]:\n{c['text']}"
        for c in chunks
    ]
    context_str = "\n\n".join(context_blocks)

    # 2. Stream tokens live from Gemini
    stream = client.models.generate_content_stream(
        model=settings.llm_model,
        contents=f"Context:\n{context_str}\n\nQuestion: {query}",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,
        ),
    )
    for part in stream:
        if part.text:
            yield f"data: {json.dumps({'type': 'token', 'text': part.text})}\n\n"

    yield f"data: {json.dumps({'type': 'done'})}\n\n"