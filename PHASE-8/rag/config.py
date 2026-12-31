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

# "openai" (default) or "local" — lets ingestion/retrieval run fully offline
# (no OpenAI dependency at all for embeddings) while e.g. account/network
# access gets sorted out. Deployment-wide, not per-request: whatever embedded
# your stored chunks has to match whatever embeds the query, or search
# results are meaningless — a per-request override would risk silently
# mixing incompatible vector spaces.
EMBEDDING_PROVIDER_TYPE = os.getenv("EMBEDDING_PROVIDER_TYPE", "openai")
LOCAL_EMBEDDING_MODEL = "all-MiniLM-L6-v2"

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
# Collection name is derived from the active embedding provider on purpose:
# OpenAI (1536-dim) and the local model (384-dim) produce incompatible vector
# spaces, so switching providers automatically routes to a separate, correctly-
# sized collection instead of risking a dimension mismatch against old data.
MILVUS_COLLECTION_NAME = f"docs_{EMBEDDING_PROVIDER_TYPE}"
EMBEDDING_DIM = 1536 if EMBEDDING_PROVIDER_TYPE == "openai" else 384
MILVUS_INDEX_TYPE = "HNSW"
MILVUS_METRIC_TYPE = "COSINE"

REDIS_HOST = "localhost"
REDIS_PORT = "6379"
# Different Redis DBs (same instance) for broker vs. result backend, mirroring
# the reference repo's pattern — keeps queued-task traffic and finished-result
# storage logically separate even though they share one Redis container.
CELERY_BROKER_URL = f"redis://{REDIS_HOST}:{REDIS_PORT}/0"
CELERY_BACKEND_URL = f"redis://{REDIS_HOST}:{REDIS_PORT}/1"
