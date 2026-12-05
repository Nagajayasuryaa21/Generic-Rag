from abc import ABC, abstractmethod


class VectorStore(ABC):
    """
    Pure storage + search. Never calls an embedding provider itself — callers
    hand it embeddings they already computed. Never leaks a concrete library
    type (e.g. chromadb.Collection) through this interface, so a future
    MilvusStore can implement the exact same contract.
    """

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
