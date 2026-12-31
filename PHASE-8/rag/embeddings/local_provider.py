"""
A fully local EmbeddingProvider, backed by sentence-transformers' bi-encoder
models instead of OpenAI's API — so ingestion/retrieval can run with zero
network dependency for embeddings, useful while OpenAI account/IP access gets
sorted out. Implements the exact same interface as OpenAIEmbeddingProvider
(rag/embeddings/base.py), so nothing else in the app needs to know or care
which one is active — same payoff as the VectorStore interface in Phase 7.

Important: this produces a DIFFERENT, INCOMPATIBLE vector space from OpenAI's
embeddings — different model, different dimensionality (384 here vs. 1536 for
text-embedding-3-small). That's exactly why rag/config.py derives the Milvus
collection name from EMBEDDING_PROVIDER_TYPE — switching providers routes to a
separate collection automatically, rather than risking a dimension mismatch
or silently-meaningless search results against old data.
"""

from sentence_transformers import SentenceTransformer

from rag.embeddings.base import EmbeddingProvider


class LocalEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts).tolist()
