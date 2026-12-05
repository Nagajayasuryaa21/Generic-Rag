"""
This is the new piece Phase 1 didn't have: an orchestration layer that wires
the independent pieces (loader, chunker, embedding provider, vector store,
generator) together, without any of those pieces knowing about each other.

In Phase 1's main(), all of this wiring was inline in one function, directly
calling concrete functions. The point of this phase is dependency injection:
these pipeline classes take an EmbeddingProvider and a VectorStore as
constructor arguments (interfaces, not concrete classes) — so cli.py decides
*which* concrete implementations to use, and the pipeline code itself never
hardcodes "OpenAI" or "Chroma" anywhere. That's what makes Phase 7 (swapping
in Milvus) possible without editing this file at all.
"""

from rag.embeddings.base import EmbeddingProvider
from rag.vectorstore.base import VectorStore
from rag.ingestion.loader import load_documents
from rag.ingestion.chunking import chunk_text
from rag.config import CHUNK_SIZE, CHUNK_OVERLAP
from rag.generation.llm import generate_answer
class IngestionPipeline:
    def __init__(self, embedding_provider: EmbeddingProvider, vector_store: VectorStore):
        """TODO: store both arguments on self."""
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
      #   raise NotImplementedError
   

    def ingest(self, data_dir: str) -> None:
       """
        TODO, in order:
        1. load_documents(data_dir) from rag.ingestion.loader
        2. for each (filename, text), chunk_text(...) from
           rag.ingestion.chunking, and build the same per-chunk dicts you used
           in Phase 1 ({"id", "text", "source", "chunk_index"})
        3. decide whether to skip embedding: this is where the Phase 1
           count()-vs-len(chunks) check belongs now — call
           self.vector_store.count() yourself, compare it, and only call
           self.embedding_provider.embed(...) if you actually need to insert
        4. if inserting: embed the chunk texts, then self.vector_store.add(...)
           with the ids/embeddings/documents/metadatas built from the chunks
        """
       documents = load_documents(data_dir)
       allchunks = []
       for filename,text in documents:
          for i,text in enumerate(chunk_text(text = text, chunk_size = CHUNK_SIZE, overlap = CHUNK_OVERLAP)):
             allchunks.append(
                {
                   "id":f"{filename}-{i}",
                   "text":text,
                   "chunk_index":i,
                   "source":filename
                }
             )
       try:
            if self.vector_store.count() == len(allchunks):
               print(f"Chunk Already Present skipping the embedding")   
            else:
               if self.vector_store.count() > 0:
                  self.vector_store.reset()
               embeddings = self.embedding_provider.embed([chunk["text"] for chunk in allchunks])
               
               self.vector_store.add(
                  ids=[chunk["id"] for chunk in allchunks],
                  embeddings=embeddings,
                  documents=[chunk["text"] for chunk in allchunks],
                  metadatas=[{"source":chunk["source"],"chunk_index":chunk["chunk_index"]} for chunk in allchunks]
               )
               print("Data ingested in vector db")
       except Exception as e:
            print("Something went wrong in ingest flow")         


class RetrievalPipeline:
    def __init__(self, embedding_provider: EmbeddingProvider, vector_store: VectorStore):
        """TODO: same as IngestionPipeline.__init__."""
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
      #   raise NotImplementedError
      

    def ask(self, question: str, top_k: int) -> dict:
        """
        TODO, in order:
        1. embed the question via self.embedding_provider
        2. self.vector_store.query(...) with that embedding and top_k
        3. call generate_answer(question, <retrieved chunk texts>) from
           rag.generation.llm
        4. return something the CLI can print — e.g. a dict with the answer
           text AND the retrieved chunks/metadata/distances, so the CLI can
           print retrieval info before the answer, same as Phase 1 did.
           (Design choice: what exactly goes in this dict is up to you.)
        """
        query_embeddings = self.embedding_provider.embed([question])
        query_response = self.vector_store.query(query_embeddings,top_k)
        llm_response = generate_answer(question=question,retrieved_chunks=query_response["documents"][0] or [])
        return {
           **query_response,
           "llm_response":llm_response
        }
        
        
