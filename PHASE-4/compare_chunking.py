"""
Run all three chunking strategies on the same document and compare them side
by side. This phase's whole point is seeing the difference with your own
eyes, not just having three functions that happen to type-check.

Run with:
    python compare_chunking.py

TODO, in order:
1. Load a document — reuse load_documents("data") from rag.ingestion.loader,
   and just take the first (filename, text) pair back (e.g. sample.txt).
2. Construct one OpenAIEmbeddingProvider() — semantic_chunk needs it.
3. For strategy in ["fixed", "recursive", "semantic"]:
   - call chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP, strategy=strategy,
     embedding_provider=<the provider from step 2>)
     (CHUNK_SIZE/CHUNK_OVERLAP are in rag.config)
   - print: the strategy name, number of chunks produced, and the
     min/max/average chunk length in characters
   - print the first 2-3 chunks' first ~60 and last ~60 characters, so you
     can SEE where each strategy cuts — does fixed-size slice mid-word or
     mid-sentence? Do recursive/semantic land on cleaner boundaries?

There's no assertion or pass/fail at the end of this script on purpose — it's
for you to read the output and form an opinion: which strategy produces the
most readable chunks on this document? Does semantic chunking produce a
noticeably different chunk count than the other two? Does that make sense
given what the document is actually about (five distinct chapters)?
"""


from mimetypes import init

from rag.ingestion.loader import load_documents
from dependencies import get_embedding_provider
from rag.ingestion.chunking import chunk_text
from rag.config import CHUNK_SIZE, CHUNK_OVERLAP

def main():
  # embedding_provider = get_embedding_provider()
  # lst_document = load_documents("./data")
  # for strategy in ["fixed", "recursive", "semantic"]:
  embedding_provider = get_embedding_provider()
  filename, text = load_documents("./data")[0]      # first (filename, text) pair
  print(f"Document: {filename} ({len(text)} chars)\n")

  for strategy in ["fixed", "recursive", "semantic"]:
    chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP,
                        strategy=strategy,
                        embedding_provider=embedding_provider)
    lengths = [len(c) for c in chunks]

    print(f"=== {strategy} ===")
    print(f"chunks: {len(chunks)}  min: {min(lengths)}  "
          f"max: {max(lengths)}  avg: {sum(lengths) / len(lengths):.0f}")

    for c in chunks[:3]:
      print(f"  START: {c[:60]!r}")
      print(f"  END:   {c[-60:]!r}")
      print()
    

if __name__ == "__main__":
  main()