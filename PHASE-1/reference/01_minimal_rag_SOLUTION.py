"""
Phase 1: the whole RAG loop in one file, no framework.

RAG = Retrieval-Augmented Generation. An LLM only knows what was in its training
data, so it can't answer questions about *your* documents. RAG fixes this by:
  1. Breaking your documents into small chunks ahead of time.
  2. Turning each chunk into a vector (a list of numbers) that captures its meaning
     — this is an "embedding". Chunks about similar topics end up as nearby vectors.
  3. Storing those vectors in a vector database.
  4. At question time: embed the question the same way, then find the stored chunks
     whose vectors are closest to it ("nearest neighbor search" / "semantic search").
  5. Paste those chunks into the LLM's prompt as context, and ask it to answer using
     only that context. This "grounds" the answer in your real documents instead of
     the model guessing or hallucinating.

Run it:
    python 01_minimal_rag.py "What is an escalation?"
"""

import glob
import os
import sys

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
CHUNK_SIZE = 800   # characters per chunk
CHUNK_OVERLAP = 100  # characters shared between consecutive chunks
TOP_K = 4            # how many chunks to retrieve per question

client = OpenAI()


def load_documents(data_dir: str) -> list[tuple[str, str]]:
    """Returns a list of (filename, full_text) for every .txt file in data_dir."""
    docs = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.txt"))):
        with open(path, "r", encoding="utf-8") as f:
            docs.append((os.path.basename(path), f.read()))
    return docs


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Fixed-size sliding-window chunking, written by hand so the mechanics are visible.

    Overlap exists because a fact can straddle a chunk boundary — without overlap,
    a sentence cut in half at the edge of two chunks might not be fully retrievable
    by either one. This is the crudest chunking strategy: it ignores sentence and
    paragraph boundaries entirely. Later phases replace this with smarter strategies.
    """
    chunks = []
    start = 0
    step = chunk_size - overlap
    while start < len(text):
        chunk = text[start:start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks


def embed(texts: list[str]) -> list[list[float]]:
    """Calls OpenAI's embedding API. Batched: one request for many texts at once."""
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


def build_collection(chunks: list[dict]) -> chromadb.Collection:
    """
    chunks: list of {"id", "text", "source", "chunk_index"}.

    ChromaDB stores the embedding alongside the original text and metadata, and
    handles the nearest-neighbor search for us (we don't implement cosine similarity
    by hand here — that's the vector database's job).
    """
    chroma_client = chromadb.PersistentClient(path="chroma_data")
    collection = chroma_client.get_or_create_collection(
        name="docs", metadata={"hnsw:space": "cosine"}
    )

    # Idempotency check: if we've already embedded these exact chunks in a prior
    # run, don't burn API calls and money re-embedding them every time we run the
    # script. This is the crudest possible cache — later phases do this properly.
    if collection.count() == len(chunks):
        print(f"[ingest] collection already has {len(chunks)} chunks, skipping re-embedding")
        return collection

    if collection.count() > 0:
        chroma_client.delete_collection("docs")
        collection = chroma_client.get_or_create_collection(
            name="docs", metadata={"hnsw:space": "cosine"}
        )

    print(f"[ingest] embedding {len(chunks)} chunks via {EMBEDDING_MODEL}...")
    embeddings = embed([c["text"] for c in chunks])

    collection.add(
        ids=[c["id"] for c in chunks],
        embeddings=embeddings,
        documents=[c["text"] for c in chunks],
        metadatas=[{"source": c["source"], "chunk_index": c["chunk_index"]} for c in chunks],
    )
    print(f"[ingest] stored {len(chunks)} chunks in chroma_data/")
    return collection


def retrieve(collection: chromadb.Collection, question: str, top_k: int) -> dict:
    """Embeds the question and asks Chroma for the top_k nearest chunks."""
    question_embedding = embed([question])[0]
    return collection.query(query_embeddings=[question_embedding], n_results=top_k)


def generate_answer(question: str, retrieved_chunks: list[str]) -> str:
    """
    Stuffs retrieved chunks into the prompt as context ("context stuffing") and asks
    the LLM to answer using only that context. This single instruction is what turns
    a generic chat model into a grounded Q&A system over your documents.
    """
    context = "\n\n---\n\n".join(retrieved_chunks)
    messages = [
        {
            "role": "system",
            "content": (
                "Answer the user's question using ONLY the context below. "
                "If the context doesn't contain the answer, say you don't know — "
                "do not make anything up.\n\nContext:\n" + context
            ),
        },
        {"role": "user", "content": question},
    ]
    response = client.chat.completions.create(model=CHAT_MODEL, messages=messages)
    return response.choices[0].message.content


def main():
    question = sys.argv[1] if len(sys.argv) > 1 else input("Question: ")

    documents = load_documents("data")
    if not documents:
        print("No .txt files found in data/. Add one and re-run.")
        return

    all_chunks = []
    for filename, text in documents:
        for i, chunk in enumerate(chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)):
            all_chunks.append({
                "id": f"{filename}-{i}",
                "text": chunk,
                "source": filename,
                "chunk_index": i,
            })

    collection = build_collection(all_chunks)
    results = retrieve(collection, question, TOP_K)

    retrieved_texts = results["documents"][0]
    retrieved_meta = results["metadatas"][0]
    retrieved_dist = results["distances"][0]

    print("\n[retrieval] top chunks used as context:")
    for text, meta, dist in zip(retrieved_texts, retrieved_meta, retrieved_dist):
        preview = text.replace("\n", " ")[:90]
        print(f"  - {meta['source']} #{meta['chunk_index']} (distance={dist:.4f}): {preview}...")

    answer = generate_answer(question, retrieved_texts)
    print("\n[answer]")
    print(answer)


if __name__ == "__main__":
    main()
