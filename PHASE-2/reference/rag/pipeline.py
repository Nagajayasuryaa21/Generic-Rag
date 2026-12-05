from rag.config import CHUNK_OVERLAP, CHUNK_SIZE
from rag.embeddings.base import EmbeddingProvider
from rag.generation.llm import generate_answer
from rag.ingestion.chunking import chunk_text
from rag.ingestion.loader import load_documents
from rag.vectorstore.base import VectorStore


class IngestionPipeline:
    def __init__(self, embedding_provider: EmbeddingProvider, vector_store: VectorStore):
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store

    def ingest(self, data_dir: str) -> None:
        documents = load_documents(data_dir)

        all_chunks = []
        for filename, text in documents:
            for i, chunk in enumerate(chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)):
                all_chunks.append({
                    "id": f"{filename}-{i}",
                    "text": chunk,
                    "source": filename,
                    "chunk_index": i,
                })

        if self.vector_store.count() == len(all_chunks):
            print(f"[ingest] store already has {len(all_chunks)} chunks, skipping re-embedding")
            return

        if self.vector_store.count() > 0:
            self.vector_store.reset()

        embeddings = self.embedding_provider.embed([c["text"] for c in all_chunks])
        self.vector_store.add(
            ids=[c["id"] for c in all_chunks],
            embeddings=embeddings,
            documents=[c["text"] for c in all_chunks],
            metadatas=[{"source": c["source"], "chunk_index": c["chunk_index"]} for c in all_chunks],
        )
        print(f"[ingest] stored {len(all_chunks)} chunks")


class RetrievalPipeline:
    def __init__(self, embedding_provider: EmbeddingProvider, vector_store: VectorStore):
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store

    def ask(self, question: str, top_k: int) -> dict:
        query_embedding = self.embedding_provider.embed([question])[0]
        results = self.vector_store.query(query_embedding, top_k)

        retrieved = [
            {"text": text, "meta": meta, "distance": distance}
            for text, meta, distance in zip(
                results["documents"][0], results["metadatas"][0], results["distances"][0]
            )
        ]
        answer = generate_answer(question, [r["text"] for r in retrieved])
        return {"answer": answer, "retrieved": retrieved}
