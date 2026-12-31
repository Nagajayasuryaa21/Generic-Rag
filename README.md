# RAG From Scratch

A learning project: build a generic Retrieval-Augmented Generation (RAG) system
incrementally, phase by phase, understanding every piece before adding the next.
This mirrors the architecture of a production RAG system (FastAPI + Celery + Milvus +
hybrid search + reranking) but starts minimal and grows. Each phase lives in its own
`PHASE-N/` folder; shared infra (`.venv`, `.env`, `requirements.txt`) lives at the
project root and is reused across phases.

## Setup (once, shared across all phases)

```bash
cd /Users/jayasurya/Documents/PYTHON_LEARN/RAG
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in OPENAI_API_KEY
```

## Phase 1: Minimal RAG loop — `PHASE-1/`

One script, no framework: load `data/*.txt` → chunk → embed (OpenAI) → store (ChromaDB)
→ embed question → retrieve nearest chunks → stuff into prompt → generate answer.

```bash
cd PHASE-1
source ../.venv/bin/activate
python 01_minimal_rag.py "What is an escalation?"
```

`PHASE-1/reference/01_minimal_rag_SOLUTION.py` is a reference implementation — avoid
looking at it unless you're stuck and ask for it directly.

## Phase 2: Modularized package + CLI — `PHASE-2/`

Same logic as Phase 1, split into a proper package with swappable
embedding/vector-store providers behind abstract interfaces (dependency injection),
mirroring the reference repo's `services/` separation and factory pattern.

```bash
cd PHASE-2
source ../.venv/bin/activate
python cli.py ingest ./data      # point at a data dir, e.g. ../PHASE-1/data
python cli.py ask "What is an escalation?"
```

Structure:
```
PHASE-2/
  cli.py                     # argparse entrypoint: ingest / ask
  rag/
    config.py                # shared constants/env (given, not an exercise)
    ingestion/
      loader.py              # load_documents()
      chunking.py            # chunk_text()
    embeddings/
      base.py                # EmbeddingProvider interface
      openai_provider.py     # OpenAIEmbeddingProvider
    vectorstore/
      base.py                # VectorStore interface
      chroma_store.py        # ChromaVectorStore
    generation/
      llm.py                 # generate_answer()
    pipeline.py               # IngestionPipeline / RetrievalPipeline (orchestration)
```

## Phase 3: FastAPI service — `PHASE-3/`

Same `rag/` package carried forward unchanged (already working), with a web layer on
top: `POST /ingest` and `POST /query` endpoints, Pydantic request/response schemas,
and singleton providers via FastAPI's dependency injection instead of cli.py's
rebuild-every-invocation model.

```bash
cd PHASE-3
source ../.venv/bin/activate
uvicorn main:app --reload
# then, in another terminal:
curl -X POST localhost:8000/ingest -H "Content-Type: application/json" -d '{"data_dir": "./data"}'
curl -X POST localhost:8000/query  -H "Content-Type: application/json" -d '{"question": "What is an escalation?"}'
# or open http://localhost:8000/docs
```

Structure:
```
PHASE-3/
  main.py                  # FastAPI app: POST /ingest, POST /query
  schemas.py                # IngestRequest/Response, QueryRequest/Response, SourceChunk
  dependencies.py            # cached singleton EmbeddingProvider/VectorStore/pipelines
  rag/                        # carried forward from PHASE-2, unchanged
```

## Phase 4: Chunking strategies — `PHASE-4/`

`PHASE-3/`'s package and API carried forward unchanged, except
`rag/ingestion/chunking.py`, which grows from one fixed-size strategy into three:
`fixed_size_chunk` (unchanged), `recursive_chunk` (LangChain's
`RecursiveCharacterTextSplitter` — paragraph/sentence/word boundaries before falling
back to raw slicing), and `semantic_chunk` (sentence-embed, break where consecutive
sentences' cosine distance spikes — boundaries decided by meaning, not character
count). A `chunk_text(..., strategy=...)` dispatcher picks between them; existing
callers that don't pass `strategy` default to `"fixed"`, unchanged from Phase 1-3.

```bash
cd PHASE-4
source ../.venv/bin/activate
python compare_chunking.py    # prints chunk counts/sizes/boundaries side by side
```

## Phase 5: Hybrid search — `PHASE-5/`

`PHASE-4/` carried forward, plus a new `rag/retrieval/` subpackage:
`bm25_index.py` (sparse keyword search via `rank_bm25`'s Okapi BM25 — exact-token
matching that vector search alone can miss) and `fusion.py` (hand-rolled Reciprocal
Rank Fusion, merging dense + sparse ranked lists by position rather than raw score,
since a vector distance and a BM25 score aren't on comparable scales). `VectorStore`
gained a `get_all()` method so the BM25 index can be built from the current corpus.
`RetrievalPipeline.ask()` gained a `mode` parameter — `"vector"` (unchanged),
`"keyword"` (BM25 alone), `"hybrid"` (both, merged via RRF) — exposed through the API
as `QueryRequest.mode`.

```bash
cd PHASE-5
source ../.venv/bin/activate
uvicorn main:app --reload
curl -X POST localhost:8000/query -H "Content-Type: application/json" \
     -d '{"question": "What is an escalation?", "mode": "hybrid"}'
```

## Phase 6: Reranking — `PHASE-6/`

`PHASE-5/` carried forward, plus `rag/retrieval/reranker.py`: a local
`sentence-transformers` CrossEncoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`, runs
entirely offline after first download — no OpenAI key needed for this part). Unlike
the bi-encoder embeddings used everywhere else (query and document encoded
separately, compared by cosine similarity — fast, precomputable), a cross-encoder
scores a (query, document) pair together in one forward pass — slower, but far more
accurate — so it's only applied to a small candidate pool pulled by `hybrid` mode,
never the whole corpus. Exposed through the API as `QueryRequest.rerank` (only
takes effect in `"hybrid"` mode).

```bash
cd PHASE-6
source ../.venv/bin/activate
uvicorn main:app --reload
curl -X POST localhost:8000/query -H "Content-Type: application/json" \
     -d '{"question": "What is an escalation?", "mode": "hybrid", "rerank": true}'
```

## Phase 7: Milvus — `PHASE-7/`

`PHASE-6/` carried forward, plus `docker-compose.yml` (standalone Milvus, single
container with embedded etcd + local disk storage — not the classic etcd+MinIO
template, since MinIO's Docker image is now gated behind a login wall) and
`rag/vectorstore/milvus_store.py` — a new `MilvusVectorStore` implementing the
exact same `VectorStore` interface as `ChromaVectorStore`. This is the payoff for
Phase 2's interface design: once it's done, swapping `dependencies.py`'s
`get_vector_store()` from `ChromaVectorStore()` to `MilvusVectorStore()` is the
*only* other change needed anywhere in the app — `pipeline.py`, `bm25_index.py`,
`main.py` stay untouched. Needs an explicit schema (Milvus is typed/columnar, not
schemaless like Chroma's metadata dicts) and an index (HNSW, COSINE metric).

Also added `rag/embeddings/local_provider.py` (`LocalEmbeddingProvider`, a fully
offline `sentence-transformers` bi-encoder) for whenever OpenAI account/billing
access is unavailable — toggled via the `EMBEDDING_PROVIDER_TYPE` env var
(`openai` default | `local`), deployment-wide rather than per-request since
switching embedding models means an incompatible vector space. The Milvus
collection name is derived from it (`docs_openai` / `docs_local`) so switching
never risks a dimension mismatch against old data.

```bash
cd PHASE-7
docker compose up -d        # starts Milvus; first run pulls ~1-2GB of images
source ../.venv/bin/activate
EMBEDDING_PROVIDER_TYPE=local uvicorn main:app --reload   # or omit for OpenAI
docker compose down         # when done (add -v to also wipe stored data)
```

## Phase 8: Async ingestion — `PHASE-8/`

`PHASE-7/` carried forward, plus `docker-compose.yml` (a single Redis container —
Celery's broker and result backend) and a new `rag/tasks/` subpackage:
`celery_app.py` (the Celery application, broker=Redis DB#0, backend=Redis DB#1)
and `ingestion_task.py` (`ingest_task`, a `@celery_app.task` wrapping
`IngestionPipeline.ingest()`, running in a completely separate worker process —
started via `taskrun.sh`, not inside the FastAPI server at all). `POST /ingest`
now enqueues this task and returns a `task_id` almost instantly instead of
blocking on the full ingestion; a new `GET /ingest-status/{task_id}` polls
Celery's own state (`PENDING`/`STARTED`/`SUCCESS`/`FAILURE`) and the result once
it's done.

```bash
cd PHASE-8
docker compose up -d                                    # starts Redis
source ../.venv/bin/activate
./taskrun.sh                                             # in one terminal: the worker
uvicorn main:app --reload                                # in another: the API
curl -X POST localhost:8000/ingest -H "Content-Type: application/json" -d '{"data_dir": "./data"}'
curl localhost:8000/ingest-status/<task_id from above>
```

## Roadmap

1. **Core RAG loop** — `PHASE-1/`
2. **Modularize** — `PHASE-2/`: package structure, pluggable providers via interfaces, CLI
3. **FastAPI service** — `PHASE-3/`: `POST /ingest`, `POST /query` endpoints
4. **Chunking strategies** — `PHASE-4/`: recursive, semantic, compare against fixed-size
5. **Hybrid search** — `PHASE-5/`: BM25 + vector, merged with Reciprocal Rank Fusion
6. **Reranking** — `PHASE-6/`: local cross-encoder re-scores candidates before generation
7. **Milvus** — `PHASE-7/`: swap ChromaDB for Milvus (matches production), same store interface
8. **Async ingestion** — `PHASE-8/`: Celery + Redis, task-based ingestion with status polling
9. **Stretch** — Postgres metadata, chat history, retrieval eval harness
