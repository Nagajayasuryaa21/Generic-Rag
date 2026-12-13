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
