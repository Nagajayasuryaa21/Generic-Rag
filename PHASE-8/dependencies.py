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
from rag.embeddings.local_provider import LocalEmbeddingProvider
from rag.vectorstore.base import VectorStore
from rag.vectorstore.chroma_store import ChromaVectorStore
from rag.vectorstore.milvus_store import MilvusVectorStore
from rag.pipeline import IngestionPipeline, RetrievalPipeline
from rag.retrieval.bm25_index import BM25Index
from rag.retrieval.reranker import CrossEncoderReranker
from rag.config import RERANK_MODEL, EMBEDDING_PROVIDER_TYPE, LOCAL_EMBEDDING_MODEL
from sentence_transformers import CrossEncoder

@lru_cache
def get_embedding_provider() -> EmbeddingProvider:
      # EMBEDDING_PROVIDER_TYPE comes from the EMBEDDING_PROVIDER_TYPE env var
      # (rag/config.py) — "openai" (default) or "local". Deployment-wide, not
      # per-request; see the comment in config.py for why.
      if EMBEDDING_PROVIDER_TYPE == "local":
          return LocalEmbeddingProvider(LOCAL_EMBEDDING_MODEL)
      return OpenAIEmbeddingProvider()

@lru_cache
def get_vector_store() -> VectorStore:
    # --- Phase 7 ---
    # TODO: this is THE swap. Change the line below from ChromaVectorStore()
    # to MilvusVectorStore() (once rag/vectorstore/milvus_store.py is done)
    # and nothing else in this file, or in pipeline.py, bm25_index.py, or
    # main.py, needs to change at all. That's the entire point of this phase.
    # return ChromaVectorStore()
    return MilvusVectorStore()
@lru_cache
def get_reranker() -> CrossEncoderReranker:
    return CrossEncoderReranker(RERANK_MODEL)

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
      bm25_index = Depends(get_bm25_index),
      reranker = Depends(get_reranker)
  ) -> RetrievalPipeline:
    return RetrievalPipeline(embedding_provider=embedding_provider,vector_store=vector_store, bm25_index=bm25_index, reranker=reranker)

