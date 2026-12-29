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
from rag.retrieval.reranker import CrossEncoderReranker
from rag.config import RERANK_MODEL
from sentence_transformers import CrossEncoder

@lru_cache
def get_embedding_provider() -> EmbeddingProvider:
      return OpenAIEmbeddingProvider()
  
@lru_cache
def get_vector_store() -> VectorStore:
    return ChromaVectorStore()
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


# --- Phase 6 addition ---
# TODO: @lru_cache
#       def get_reranker() -> CrossEncoderReranker:
#           return CrossEncoderReranker(RERANK_MODEL)
#
# Unlike get_bm25_index above, THIS one should be cached, same reasoning as
# get_embedding_provider/get_vector_store: the reranker model doesn't depend
# on what's currently in the vector store at all — it's a fixed pretrained
# model applied to whatever candidate pool it's handed. There's no staleness
# risk here, and loading the model's weights isn't something you want to
# redo on every single request.
#
# Then add `reranker = Depends(get_reranker)` as a new parameter to
# get_retrieval_pipeline below, and pass it through to RetrievalPipeline(...).


def get_retrieval_pipeline(
      embedding_provider: EmbeddingProvider = Depends(get_embedding_provider),
      vector_store: VectorStore = Depends(get_vector_store),
      bm25_index = Depends(get_bm25_index),
      reranker = Depends(get_reranker)
  ) -> RetrievalPipeline:
    return RetrievalPipeline(embedding_provider=embedding_provider,vector_store=vector_store, bm25_index=bm25_index, reranker=reranker)

