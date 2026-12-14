"""
Same reasoning as rag/embeddings/base.py: this is the interface that lets
Phase 7 swap ChromaDB for Milvus later without changing a single line of
pipeline code, mirroring how the reference repo's app/db/milvus_client.py is
the only place that knows about Milvus specifically.

TODO:
- define an abstract base class `VectorStore` (abc.ABC + @abstractmethod)
- think about what the minimum set of operations the pipeline actually needs
  is. From Phase 1's build_collection() and retrieve(), you need at least:
    - something that stores chunks + their already-computed embeddings +
      metadata (pure storage — it should NOT call an embedding provider
      itself; that stays the pipeline's job, see rag/pipeline.py)
    - something that, given a query embedding and a top_k, returns the
      nearest matches
    - something that reports how many items are currently stored (the
      pipeline needs this to decide whether to skip re-embedding — Phase 1
      mixed that decision into build_collection(); Phase 2 is explicitly
      about pulling storage and orchestration apart)
  Decide the exact method names/signatures yourself — there's no single
  right answer, but keep it minimal: don't add methods nothing calls yet.

Write the class below this docstring — nothing is pre-stubbed here, same
reason as the embeddings base class.
"""


from abc import ABC, abstractmethod
from gc import collect

import chromadb


class VectorStore(ABC):
  
  # @abstractmethod
  # def build_collection(chunks: list[dict]) -> chromadb.Collection:
  #   """Complete the Code"""
  
  @abstractmethod
  def add(
      self,
      ids: list[str],
      embeddings: list[list[float]],
      documents: list[str],
      metadatas: list[dict],
  ) -> None:
      """Store chunks alongside their already-computed embeddings."""

  @abstractmethod
  def query(self, query_embedding: list[float], top_k: int) -> dict:
      """Return the top_k nearest neighbors for a single query embedding."""

  @abstractmethod
  def count(self) -> int:
      """How many items are currently stored."""

  @abstractmethod
  def reset(self) -> None:
      """Clear everything out, for when stored data is stale/mismatched."""

  # --- Phase 5 addition ---
  # BM25Index (rag/retrieval/bm25_index.py) needs every chunk's id, text, and
  # metadata up front to build its sparse index — unlike vector search, BM25
  # can't be queried one embedding at a time, it needs the whole corpus.
  #
  # TODO:
  # @abstractmethod
  # def get_all(self) -> dict:
  #     """Return every stored item: {"ids": [...], "documents": [...], "metadatas": [...]}."""
  #
  # Add this the same way you added the methods above — same minimal,
  # pure-storage contract (no embedding/BM25 logic belongs in this interface).


  @abstractmethod
  def get_all(self) -> dict:
    """Return every stored item: {"ids": [...], "documents": [...], "metadatas": [...]}."""