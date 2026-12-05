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

Fill in every function below. Run it with:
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
CHUNK_SIZE = 800     # characters per chunk — feel free to tune
CHUNK_OVERLAP = 100  # characters shared between consecutive chunks
TOP_K = 4            # how many chunks to retrieve per question

client = OpenAI()


def load_documents(data_dir: str) -> list[tuple[str, str]]:
    """
    Read every .txt file in data_dir.

    Returns a list of (filename, full_text) tuples. You need the filename kept
    alongside the text because later, every chunk has to remember which source
    document it came from (for citing sources and for debugging retrieval).

    TODO:
    - use glob.glob(os.path.join(data_dir, "*.txt")) to find the files
      (sort the results so runs are deterministic)
    - for each path, open it, read its contents, and record
      (os.path.basename(path), text) in a list
    - return that list
    """
    try:
        l1 = []
        directory = data_dir
        for file in os.listdir(directory):
            if file.endswith(".txt"):
                with open(f"{directory}/{file}","r") as f:
                    load = f.read()
                l1.append((file,load))
        print(l1)
        return l1
    except Exception as e:
        print (f"Error in Loading Files in directory {data_dir}")
        return []
    # raise NotImplementedError


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Split `text` into overlapping fixed-size chunks (by character count).

    This is the crudest possible chunking strategy: a hard cut every
    `chunk_size` characters, ignoring sentence/paragraph boundaries entirely.
    `overlap` exists because a fact can straddle a chunk boundary — without
    overlap, a sentence cut in half at the edge of two chunks might not be
    fully retrievable by either one. With overlap, the tail of chunk N
    reappears at the start of chunk N+1, so a straddling fact still lands
    fully inside at least one chunk.

    TODO:
    - walk through `text` with a sliding window of width `chunk_size`
    - advance the window start by (chunk_size - overlap) each step, not by
      chunk_size — that's what creates the overlap
    - strip whitespace from each piece, and skip it if it ends up empty
    - stop once you've covered the whole string
    - return the list of chunk strings
    """
    try:
        text = text.strip()
        if not text:
            return []
        prefix = ""
        value = ""
        lst=[]
        for i in text:
            value += i
            if len(value) == chunk_size:
                prefix = value[overlap*-1:]
                lst.append(value)
                value = prefix
        lst.append(value)
        return lst
    except Exception as e:
        print(f"Error while processing the chunk for text: {text}")
        return []


def embed(texts: list[str]) -> list[list[float]]:
    """
    Turn a list of strings into a list of embedding vectors, one per string,
    in the same order. Always batch this — one API call for N texts, never
    N calls for N texts.

    API shape:
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
        # response.data is a list, same order as `texts`
        # each item has an `.embedding` attribute: a list[float]

    TODO:
    - call the API as above
    - pull `.embedding` out of each item in response.data
    - return the resulting list of vectors
    """
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [items.embedding for items in response.data]
    # raise NotImplementedError


def build_collection(chunks: list[dict]) -> chromadb.Collection:
    """
    chunks: list of {"id": str, "text": str, "source": str, "chunk_index": int}

    Create/open a persistent Chroma collection on disk, and make sure every
    chunk ends up stored in it with its embedding, raw text, and metadata.

    API shape:
        chroma_client = chromadb.PersistentClient(path="chroma_data")
        collection = chroma_client.get_or_create_collection(name="docs")
        collection.add(
            ids=[...],            # parallel lists, same length, same order
            embeddings=[...],
            documents=[...],      # the raw chunk text
            metadatas=[...],      # one dict per chunk, e.g. {"source": ..., "chunk_index": ...}
        )
        collection.count()        # how many items are already stored

    TODO:
    - open the persistent client + collection as above
    - decide what to do if the collection already has data in it from a
      previous run: re-embedding every run burns API calls and money for no
      reason once the chunks haven't changed. `collection.count()` tells you
      how many items are already there — think about how you'd detect "this
      looks like the same chunk set" vs "the documents changed, start over"
      (a simple but imperfect check is fine for Phase 1 — note the limitation
      in a comment rather than over-engineering it)
    - if you do need to (re)embed: call embed() on all the chunk texts, then
      collection.add(...) with ids/embeddings/documents/metadatas built from
      `chunks`
    - return the collection
    """
    try:
        
        chroma_client = chromadb.PersistentClient(path="chroma_data")
        collection = chroma_client.get_or_create_collection(name="docs")
        
        if collection.count() == len(chunks):
                print(f"[ingest] collection already has {len(chunks)} chunks, skipping re-embedding")
                return collection
        
        if collection.count() > 0:
            chroma_client.delete_collection("docs")
            collection = chroma_client.get_or_create_collection(
                name="docs", metadata={"hnsw:space": "cosine"}
            )
        embeddings = embed([c["text"] for c in chunks])
        collection.add(
            ids=[chunk["id"] for chunk in chunks],
            embeddings=embeddings,
            documents=[chunk["text"] for chunk in chunks],
            metadatas=[{"source": c["source"], "chunk_index": c["chunk_index"]} for c in chunks],
        )
        return collection
    except Exception as e:
        print(f"Error in Build Collection")
        return None
    # raise NotImplementedError


def retrieve(collection: chromadb.Collection, question: str, top_k: int) -> dict:
    """
    Embed the question and ask Chroma for the top_k nearest chunks.

    API shape:
        collection.query(query_embeddings=[...], n_results=top_k)
        # NOTE: query_embeddings is a list of query vectors (you could search
        # for several questions at once) and the result dict's values
        # ("documents", "metadatas", "distances") are each a LIST OF LISTS —
        # one inner list per query. With a single question, you want index [0].

    TODO:
    - embed the single `question` string (embed() takes a list — wrap it)
    - call collection.query with that one embedding and n_results=top_k
    - return the raw result dict (let the caller index into [0])
    """
    return collection.query(query_embeddings=[embed([question])[0]],n_results=top_k)
    # raise NotImplementedError


def generate_answer(question: str, retrieved_chunks: list[str]) -> str:
    """
    Stuff the retrieved chunks into the prompt as context ("context stuffing")
    and ask the LLM to answer using ONLY that context. This single instruction
    is what turns a generic chat model into a grounded Q&A system over your
    documents, instead of it answering from general training knowledge.

    API shape:
        response = client.chat.completions.create(model=CHAT_MODEL, messages=[...])
        response.choices[0].message.content   # the answer text

    TODO:
    - join retrieved_chunks into a single context string (some separator
      between chunks, e.g. "\\n\\n---\\n\\n", helps the model tell them apart)
    - build a messages list: a system message that includes the context and
      instructs the model to answer only from it (and say "I don't know" if
      the context doesn't cover the question — don't let it invent answers),
      plus a user message containing the actual question
    - call the chat endpoint and return the answer text
    """
    # raise NotImplementedError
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
    """
    Wire the pieces together:
    1. Get the question from sys.argv[1] if provided, else input()
    2. load_documents("data") — if there are none, print a message and return
    3. For every (filename, text) pair, chunk it with chunk_text(), and build
       a dict per chunk: {"id", "text", "source", "chunk_index"}
       (id needs to be unique and stable, e.g. f"{filename}-{i}")
    4. build_collection(all_chunks)
    5. retrieve(collection, question, TOP_K)
    6. BEFORE generating anything: print which chunks were retrieved — source,
       chunk_index, distance. This matters: if the final answer is wrong, you
       need to be able to tell whether retrieval found the wrong chunks, or
       generation misread the right ones. Conflating the two makes RAG systems
       impossible to debug.
    7. generate_answer(question, <the retrieved chunk texts>) and print it
    """
    # raise NotImplementedError
    question = sys.argv[1] if len(sys.argv) > 1 else input("Question: ")
    
    documents = load_documents("./data")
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
    
    print(results)
    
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
