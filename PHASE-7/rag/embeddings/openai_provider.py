"""
Concrete implementation of EmbeddingProvider backed by OpenAI's embeddings API.
"""

from openai import OpenAI

from rag.config import EMBEDDING_MODEL
from rag.embeddings.base import EmbeddingProvider


class OpenAIEmbeddingProvider(EmbeddingProvider):
    def __init__(self):
        """
        TODO: create an OpenAI client (`OpenAI()`) and store it on self —
        you'll use it in embed() below.
        """
        # raise NotImplementedError
        self.client = OpenAI()

    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        TODO: same logic as Phase 1's embed() function — one batched call to
        self.client.embeddings.create(model=EMBEDDING_MODEL, input=texts),
        then pull .embedding out of each item in response.data.

        This method's signature must match the abstract method you declared
        on EmbeddingProvider in base.py exactly, or Python won't recognize
        this class as fully implementing the interface.
        """
        # raise NotImplementedError
        response = self.client.embeddings.create(input=texts,model=EMBEDDING_MODEL)
        return [item.embedding for item in response.data]
