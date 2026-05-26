# qa.py
import redis
import numpy as np
import os
from openai import AzureOpenAI
from dotenv import load_dotenv

load_dotenv()

openai_client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01")
)

valkey = redis.Redis(host="localhost", port=6379, decode_responses=False)

EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")
CHAT_DEPLOYMENT      = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")   # gpt-4o ya gpt-35-turbo
INDEX_NAME = "pdf_rag_index"


# ─── Step 1: Question → Embedding ─────────────────────────────────────────────
def get_query_embedding(question: str) -> bytes:
    response = openai_client.embeddings.create(
        model=EMBEDDING_DEPLOYMENT,
        input=question
    )
    vector = response.data[0].embedding
    return np.array(vector, dtype=np.float32).tobytes()


# ─── Step 2: Valkey mein Similar Chunks Search ────────────────────────────────
def search_similar_chunks(question: str, top_k: int = 4) -> list[str]:
    query_vector = get_query_embedding(question)

    # KNN (K-Nearest Neighbors) query — Redis Search syntax
    query = (
        f"*=>[KNN {top_k} @vector $vec AS score]"  # $vec = query vector
    )

    results = valkey.execute_command(
        "FT.SEARCH", INDEX_NAME,
        query,
        "PARAMS", "2", "vec", query_vector,   # vector parameter pass karo
        "RETURN", "2", "content", "score",    # sirf content aur score chahiye
        "SORTBY", "score",                    # score se sort (lower = more similar in cosine)
        "DIALECT", "2"                        # DIALECT 2 required for vector search
    )

    # results format: [total_count, key1, [field, val, ...], key2, ...]
    chunks = []
    total = results[0]
    for i in range(1, len(results), 2):
        fields = results[i + 1]
        # fields list ko dict mein convert karo
        field_dict = {}
        for j in range(0, len(fields), 2):
            field_dict[fields[j].decode()] = fields[j+1]

        content = field_dict.get("content", b"").decode("utf-8")
        score   = field_dict.get("score", b"0")
        chunks.append(content)

    print(f"   Found {len(chunks)} relevant chunks")
    return chunks


# ─── Step 3: Context + Question → GPT Answer ──────────────────────────────────
def generate_answer(question: str, context_chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(context_chunks)

    messages = [
        {
            "role": "system",
            "content": (
                "Tum ek helpful assistant ho. "
                "Sirf neeche diye gaye context ke basis pe answer do. "
                "Agar answer context mein nahi hai toh clearly bolo 'Mujhe is document mein yeh information nahi mili'."
            )
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}"
        }
    ]

    response = openai_client.chat.completions.create(
        model=CHAT_DEPLOYMENT,
        messages=messages,
        temperature=0.2    # low temp — factual answers chahiye hallucination nahi
    )
    return response.choices[0].message.content


# ─── Main QA Loop ─────────────────────────────────────────────────────────────
def run_qa():
    print("\n💬 PDF QA ready! (type 'exit' to quit)\n")
    while True:
        question = input("Question: ").strip()
        if question.lower() in ["exit", "quit"]:
            break

        print("🔍 Searching relevant chunks...")
        chunks  = search_similar_chunks(question, top_k=4)

        print("🤖 Generating answer...")
        answer  = generate_answer(question, chunks)

        print(f"\n📝 Answer:\n{answer}\n")
        print("-" * 60)


if __name__ == "__main__":
    run_qa()