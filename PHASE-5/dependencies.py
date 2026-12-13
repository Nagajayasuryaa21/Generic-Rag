"""
A FastAPI server is a long-running process handling many requests — unlike
Phase 2's CLI, where every invocation was a fresh process, so building a new
OpenAIEmbeddingProvider()/ChromaVectorStore() per run cost nothing extra. Here,
if every request handler constructed its own, you'd open a new Chroma client
connection on every single HTTP request.

FastAPI's dependency injection (`Depends(...)`) combined with
`functools.lru_cache` is the standard way to make a dependency a singleton:
the factory function below only actually runs once (on the first request that
needs it); every subsequent `Depends(get_embedding_provider)` reuses the same
cached instance instead of constructing a new one.

TODO:
- from functools import lru_cache
- from fastapi import Depends
- @lru_cache
  def get_embedding_provider() -> EmbeddingProvider:
      return OpenAIEmbeddingProvider()
- @lru_cache
  def get_vector_store() -> VectorStore:
      return ChromaVectorStore()
- def get_ingestion_pipeline(
      embedding_provider: EmbeddingProvider = Depends(get_embedding_provider),
      vector_store: VectorStore = Depends(get_vector_store),
  ) -> IngestionPipeline:
      construct and return one
- def get_retrieval_pipeline(...) -> RetrievalPipeline: same idea

These four functions are what main.py's endpoints will take as `Depends(...)`
parameters — that's the whole point of writing them this way instead of just
module-level globals like cli.py had.
"""




from functools import lru_cache
from fastapi import Depends
from rag.embeddings.base import EmbeddingProvider
from rag.embeddings.openai_provider import OpenAIEmbeddingProvider
from rag.vectorstore.base import VectorStore
from rag.vectorstore.chroma_store import ChromaVectorStore
from rag.pipeline import IngestionPipeline, RetrievalPipeline
from rag.retrieval.bm25_index import BM25Index

@lru_cache
def get_embedding_provider() -> EmbeddingProvider:
      return OpenAIEmbeddingProvider()
  
@lru_cache
def get_vector_store() -> VectorStore:
    return ChromaVectorStore()

def get_ingestion_pipeline(
      embedding_provider: EmbeddingProvider = Depends(get_embedding_provider),
      vector_store: VectorStore = Depends(get_vector_store),
  ) -> IngestionPipeline:
    return IngestionPipeline(embedding_provider=embedding_provider,vector_store=vector_store)

def get_bm25_index(vector_store: VectorStore = Depends(get_vector_store)) -> BM25Index:
    vector_store_response = vector_store.get_all()
    return BM25Index(ids=vector_store_response["ids"],documents=vector_store_response["documents"], metadatas=vector_store_response["metadatas"])



def get_retrieval_pipeline(
      embedding_provider: EmbeddingProvider = Depends(get_embedding_provider),
      vector_store: VectorStore = Depends(get_vector_store),
      bm25_index = Depends(get_bm25_index),  # TODO: replace with Depends(get_bm25_index)
  ) -> RetrievalPipeline:
    return RetrievalPipeline(embedding_provider=embedding_provider,vector_store=vector_store, bm25_index=bm25_index)


# --- Phase 5 addition ---
# TODO: def get_bm25_index(vector_store: VectorStore = Depends(get_vector_store)) -> BM25Index
#
# Deliberately NOT decorated with @lru_cache, unlike the two providers above.
# The embedding provider and vector store client are stable for the process's
# lifetime, so caching them is free and correct. A BM25 index is built from a
# SNAPSHOT of whatever's in the vector store right now — if you cached it the
# same way, it would go stale the moment someone ingests more documents after
# the first /query call. Rebuilding it fresh per request costs a little CPU
# but is always correct, which matters more at this project's scale.
#
# - call vector_store.get_all() to get {"ids", "documents", "metadatas"}
# - construct and return BM25Index(ids=..., documents=..., metadatas=...)
#
# Then update get_retrieval_pipeline above to depend on this instead of the
# `Depends(lambda: None)` placeholder.

