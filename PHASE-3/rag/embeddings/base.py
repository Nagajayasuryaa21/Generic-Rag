"""
Why an abstract base class here: right now there's only one embedding provider
(OpenAI), but the whole roadmap point of this phase is to make the provider
swappable without touching the pipeline code that calls it — this is the same
"factory pattern" the reference generic-rag repo uses in
app/services/embedding_factory.py to support both Vertex AI and vLLM/HuggingFace
embeddings behind one interface. Code that calls `provider.embed(texts)` should
never need to know or care which concrete provider it's talking to.

TODO:
- define an abstract base class `EmbeddingProvider` (use Python's `abc` module:
  ABC + @abstractmethod)
- it needs exactly one abstract method: something like
  `embed(self, texts: list[str]) -> list[list[float]]`
- no implementation goes in this file — this is the contract, not the logic

Write the class below this docstring (nothing is stubbed for you here on
purpose — unlike the function TODOs elsewhere, a module-level placeholder
would break every other file that tries to import and subclass this one).
"""

from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
  
  @abstractmethod
  def embed(self, texts: list[str]) -> list[list[float]]:
    """Return one embedding vector per input text, in the same order."""