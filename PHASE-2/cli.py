"""
Entry point. Run with:
    python cli.py ingest ./data
    python cli.py ask "What is an escalation?"

The argparse wiring below is given to you — it's not a RAG concept, just
command-line plumbing. The two TODOs are where you actually construct the
concrete provider/store objects and call into the pipelines you just built —
this is the one place in the whole package that's allowed to know the concrete
classes exist (OpenAIEmbeddingProvider, ChromaVectorStore). Everything else
(pipeline.py, the base classes) only ever talks to the abstract interfaces.
"""

import argparse

from rag.config import TOP_K
from rag.embeddings.openai_provider import OpenAIEmbeddingProvider
from rag.vectorstore.chroma_store import ChromaVectorStore
from rag.pipeline import RetrievalPipeline, IngestionPipeline

# retrieval_pipeline = RetrievalPipeline()

embedding_provider = OpenAIEmbeddingProvider()
vector_store = ChromaVectorStore()

def cmd_ingest(args):
    """
    TODO:
    - construct an OpenAIEmbeddingProvider and a ChromaVectorStore
    - construct an IngestionPipeline(embedding_provider, vector_store)
    - call pipeline.ingest(args.data_dir)
    """
    ingestion_pipeline = IngestionPipeline(embedding_provider=embedding_provider,vector_store=vector_store)
    ingestion_pipeline.ingest(args.data_dir)
    # raise NotImplementedError


def cmd_ask(args):
    """
    TODO:
    - construct the same two concrete objects as cmd_ingest
    - construct a RetrievalPipeline(embedding_provider, vector_store)
    - call pipeline.ask(args.question, TOP_K)
    - print retrieval info, then the answer — same shape as Phase 1's output
    """
    retrieval_pipeline = RetrievalPipeline(embedding_provider=embedding_provider,vector_store=vector_store)
    response = retrieval_pipeline.ask(args.question, TOP_K)
    print(f"Response: {response}")
    # raise NotImplementedError


def main():
    parser = argparse.ArgumentParser(description="Phase 2 RAG CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Ingest all .txt files in a directory")
    ingest_parser.add_argument("data_dir")
    ingest_parser.set_defaults(func=cmd_ingest)

    ask_parser = subparsers.add_parser("ask", help="Ask a question against the ingested docs")
    ask_parser.add_argument("question")
    ask_parser.set_defaults(func=cmd_ask)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
