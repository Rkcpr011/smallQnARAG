# ingest.py
import fitz  # PyMuPDF
import redis
import json
import os
import numpy as np
from openai import AzureOpenAI
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# ─── Clients ──────────────────────────────────────────────────────────────────
openai_client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01")
)

valkey = redis.Redis(host="localhost", port=6379, decode_responses=False)
# decode_responses=False — kyunki vectors binary bytes mein store honge

EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")
INDEX_NAME = "pdf_rag_index"
DOC_PREFIX = "pdf_doc:"          # Valkey mein keys ka prefix


# ─── Step 1: PDF → Text ───────────────────────────────────────────────────────
def extract_text_from_pdf(pdf_path: str) -> str:
    try:
        doc = fitz.open(pdf_path)
        full_text = ""
        for page_num, page in enumerate(doc):
            text = page.get_text("text")
            full_text += f"\n--- Page {page_num + 1} ---\n{text}"
            print(f"   Page {page_num + 1} extracted, chars: {len(text)}")  # debug
        
        page_count = doc.page_count
        doc.close()
        print(f"✅ Extracted text from {page_count} pages")
        return full_text
    except Exception as e:
        import traceback
        print(f"❌ PDF extraction mein error:")
        traceback.print_exc()
        return ""


# ─── Step 2: Text → Chunks ────────────────────────────────────────────────────
def split_into_chunks(text: str) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,        # ~500 characters per chunk
        chunk_overlap=50,      # overlap taaki context na tute chunk boundary pe
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_text(text)
    print(f"✅ Split into {len(chunks)} chunks")
    return chunks


# ─── Step 3: Chunk → Embedding ────────────────────────────────────────────────
def get_embedding(text: str) -> list[float]:
    response = openai_client.embeddings.create(
        model=EMBEDDING_DEPLOYMENT,
        input=text
    )
    return response.data[0].embedding


# ─── Step 4: Create Vector Index in Valkey ────────────────────────────────────
def create_vector_index(vector_dim: int):
    """
    Redis Search index banao — HNSW algorithm use karta hai
    fast approximate nearest neighbor search ke liye
    """
    try:
        # agar index pehle se exist karta hai toh delete karo
        valkey.execute_command("FT.DROPINDEX", INDEX_NAME)
        print("🗑️  Old index dropped")
    except Exception:
        pass  # index exist nahi karta, no problem

    valkey.execute_command(
        "FT.CREATE", INDEX_NAME,
        "ON", "HASH",                     # Hash data structure use karenge
        "PREFIX", "1", DOC_PREFIX,        # sirf "pdf_doc:" wali keys index hongi
        "SCHEMA",
        "content", "TEXT",                # original text (for retrieval)
        "chunk_id", "NUMERIC",            # chunk number
        "vector", "VECTOR", "HNSW", "6",  # vector field — HNSW index
            "TYPE", "FLOAT32",
            "DIM", str(vector_dim),       # embedding dimensions (1536 for text-embedding-3-small)
            "DISTANCE_METRIC", "COSINE"   # cosine similarity
    )
    print(f"✅ Vector index '{INDEX_NAME}' created (dim={vector_dim})")


# ─── Step 5: Store Chunks + Vectors in Valkey ─────────────────────────────────
def store_in_valkey(chunks: list[str], pdf_name: str):
    # pehle ek chunk embed karke dimension pata karo
    sample_vector = get_embedding(chunks[0])
    vector_dim = len(sample_vector)
    print(f"   Vector dimensions: {vector_dim}")

    create_vector_index(vector_dim)

    for i, chunk in enumerate(chunks):
        print(f"   Embedding chunk {i+1}/{len(chunks)}...", end="\r")

        vector = get_embedding(chunk)
        vector_bytes = np.array(vector, dtype=np.float32).tobytes()
        # float32 bytes mein convert — Valkey isi format mein store karta hai

        key = f"{DOC_PREFIX}{pdf_name}:{i}"   # e.g., "pdf_doc:myfile.pdf:0"

        valkey.hset(key, mapping={
            "content": chunk.encode("utf-8"),  # text
            "chunk_id": i,                     # chunk number
            "source": pdf_name.encode("utf-8"),# source file name
            "vector": vector_bytes             # embedding bytes
        })

    print(f"\n✅ Stored {len(chunks)} chunks in Valkey")


# ─── Main Ingestion Pipeline ──────────────────────────────────────────────────
def ingest_pdf(pdf_path: str):
    pdf_path = os.path.abspath(pdf_path)
    pdf_name = os.path.basename(pdf_path)
    print(f"\n📄 Processing: {pdf_name}")

    text = extract_text_from_pdf(pdf_path)
    
    if not text.strip():
        print("❌ Text extract nahi hua — PDF empty ya encrypted ho sakta hai")
        return
    
    print(f"   Total text length: {len(text)} chars")  # debug
    chunks = split_into_chunks(text)
    store_in_valkey(chunks, pdf_name)
    print(f"\n🎉 Ingestion complete!")


if __name__ == "__main__":
    pdf_path = input("PDF ka path do: ").strip()
    pdf_path = pdf_path.strip('"').strip("'")
    pdf_path = os.path.abspath(pdf_path)
    
    print(f"   Looking for file at: {pdf_path}")  # ← path debug
    
    if not os.path.exists(pdf_path):
        print(f"❌ File nahi mili: {pdf_path}")
    else:
        try:
            ingest_pdf(pdf_path)
        except Exception as e:
            import traceback
            print(f"❌ Error aaya:")
            traceback.print_exc()   # ← poora error dikhayega