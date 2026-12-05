from app.retrieval import retrieve_and_rerank
from app.generation import generate_answer

# Add 10-15 real questions from your own PDFs for your final benchmark
TEST_SET = [
    {
        "question": "How many paid annual leave days do employees get?",
        "expected_source": "sample.pdf",
        "should_answer": True,
    },
    {
        "question": "What is the capital of France?",
        "expected_source": None,
        "should_answer": False,
    },
]

retrieval_hits = 0
abstention_ok = 0

for item in TEST_SET:
    chunks = retrieve_and_rerank(item["question"], top_k=5)
    sources = [c["metadata"]["source"] for c in chunks]

    if item["should_answer"]:
        if item["expected_source"] in sources:
            retrieval_hits += 1
    else:
        ans = generate_answer(item["question"], chunks)["answer"]
        if "don't have enough information" in ans.lower():
            abstention_ok += 1

answerable = sum(1 for x in TEST_SET if x["should_answer"])
unanswerable = len(TEST_SET) - answerable

print(f"Top-5 Retrieval Hit Rate: {retrieval_hits}/{answerable}")
print(f"Out-of-Scope Abstention:  {abstention_ok}/{unanswerable}")