import argparse

from rag.config import TOP_K
from rag.embeddings.openai_provider import OpenAIEmbeddingProvider
from rag.pipeline import IngestionPipeline, RetrievalPipeline
from rag.vectorstore.chroma_store import ChromaVectorStore


def cmd_ingest(args):
    embedding_provider = OpenAIEmbeddingProvider()
    vector_store = ChromaVectorStore()
    pipeline = IngestionPipeline(embedding_provider, vector_store)
    pipeline.ingest(args.data_dir)


def cmd_ask(args):
    embedding_provider = OpenAIEmbeddingProvider()
    vector_store = ChromaVectorStore()
    pipeline = RetrievalPipeline(embedding_provider, vector_store)
    result = pipeline.ask(args.question, TOP_K)

    print("\n[retrieval] top chunks used as context:")
    for item in result["retrieved"]:
        meta = item["meta"]
        preview = item["text"].replace("\n", " ")[:90]
        print(f"  - {meta['source']} #{meta['chunk_index']} (distance={item['distance']:.4f}): {preview}...")

    print("\n[answer]")
    print(result["answer"])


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
