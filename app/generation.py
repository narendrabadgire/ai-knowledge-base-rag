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