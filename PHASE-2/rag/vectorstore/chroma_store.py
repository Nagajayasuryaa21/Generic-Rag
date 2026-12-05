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
        raise NotImplementedError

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
    
    def build_collection(chunks):
        try:
              chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
              collection = chroma_client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)
              
              if collection.count() == len(chunks):
                print(f"Chunk Already Present skipping the embedding")
                return collection
              
              if collection.count() > 0:
                chroma_client.delete_collection(name=CHROMA_COLLECTION_NAME)
                collection = chroma_client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)
              
              embeddings = EmbeddingProvider.embed([chunk["text"] for chunk in chunks])
              
              collection.add(
                  ids=[chunk["id"] for chunk in chunks],
                  embeddings=embeddings,
                  documents=[chunk["text"] for chunk in chunks],
                  metadatas=[{"source":chunk["source"],"chunk_inde":chunk["chunk_index"]} for chunk in chunks]
              )
              
              return collection
              
                
        except Exception as e:
            print(f"Error in Build_collection")
            return None
