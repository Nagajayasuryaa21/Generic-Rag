"""
Centralized configuration. This is pure plumbing (no RAG concepts here), so it's
filled in for you — just reads the same environment variables / constants you
already used directly in Phase 1's 01_minimal_rag.py, so every other module can
import from one place instead of hardcoding strings.
"""

import os

from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 4

CHROMA_PATH = "chroma_data"
CHROMA_COLLECTION_NAME = "docs"

RRF_K = 60

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_POOL_MULTIPLIER = 3   # how many extra candidates to fetch before reranking,
                             # e.g. top_k=4 -> pull 12, rerank them, keep the best 4

MILVUS_HOST = "localhost"
MILVUS_PORT = "19530"
MILVUS_COLLECTION_NAME = "docs"
EMBEDDING_DIM = 1536        # text-embedding-3-small's output size — must match
                             # the FLOAT_VECTOR field's dim exactly, or inserts
                             # will fail with a dimension-mismatch error
MILVUS_INDEX_TYPE = "HNSW"
MILVUS_METRIC_TYPE = "COSINE"
