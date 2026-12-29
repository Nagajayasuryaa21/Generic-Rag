"""
Concrete implementation of VectorStore backed by ChromaDB.
"""

import chromadb

from rag.config import CHROMA_COLLECTION_NAME, CHROMA_PATH
from rag.vectorstore.base import VectorStore
from rag.embeddings.base import EmbeddingProvider


class ChromaVectorStore(VectorStore):
    def __init__(self):
        """
        TODO: open a chromadb.PersistentClient(path=CHROMA_PATH) and
        get_or_create_collection(name=CHROMA_COLLECTION_NAME), store both (or
        just the collection) on self.
        """
        self.chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        self.collection = self.chroma_client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)
        # raise NotImplementedError

    # TODO: implement whatever methods you declared on VectorStore in base.py
    # — something like add(ids, embeddings, documents, metadatas), query(...),
    # and count(). This class should be pure storage: it takes embeddings it's
    # given and stores/searches them. It should NOT call an embedding provider
    # itself, and it should NOT contain the "skip if already ingested" check —
    # that orchestration decision moves to rag/pipeline.py, which can call
    # this store's count() before deciding whether to even compute embeddings.
    # Port the raw Chroma mechanics from Phase 1's build_collection()/retrieve()
    # (collection.add(...), collection.query(...)) — the "chunk[id]" quoting
    # bug you fixed there doesn't need rediscovering, just don't reintroduce it.
    
    def add(
            self,
            ids: list[str],
            embeddings: list[list[float]],
            documents: list[str],
            metadatas: list[dict],
        ) -> None:
            
            try:
                print("Storing Data In Chroma DB")
                self.collection.add(
                    ids=ids,
                    embeddings=embeddings,
                    documents=documents,
                    metadatas=metadatas
                )
            except Exception as e:
                print(f"Error in saving to chroma DB Error: {e} ")
    
    
    def query(self, query_embedding: list[float], top_k: int) -> dict:
            """Return the top_k nearest neighbors for a single query embedding."""
            # query_embedding is a single flat vector (per the VectorStore
            # interface); Chroma's own API wants a LIST of query vectors, so
            # wrap it here — this is the store's job, not the caller's. This
            # used to be masked by pipeline.py passing an already-doubly-nested
            # value, which happened to match Chroma's shape by coincidence but
            # broke MilvusVectorStore (which correctly expects a flat vector
            # and wraps it itself). Both are now fixed to agree on the same
            # single-flat-vector contract.
            result = self.collection.query(query_embeddings=[query_embedding], n_results=top_k)
            return result
    
    def count(self) -> int:
          """How many items are currently stored."""
          
          return self.collection.count()
      
    def reset(self) -> None:
          """Clear everything out, for when stored data is stale/mismatched."""
          self.chroma_client.delete_collection(name=CHROMA_COLLECTION_NAME)
          self.collection = self.chroma_client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)

    # TODO: implement get_all() once you've added it to VectorStore in base.py.
    # Chroma's collection.get() with no `ids` argument returns everything in
    # the collection — {"ids": [...], "documents": [...], "metadatas": [...], ...}.
    # Note this one is NOT nested in an extra list the way query()'s results
    # are (query() returns one result-list per query embedding you sent;
    # get() just returns the flat lists directly) — don't index into [0] here.
    
    def get_all(self) -> dict:
        
        all_data = self.collection.get()
        return all_data