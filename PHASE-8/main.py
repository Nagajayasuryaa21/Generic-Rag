"""
Entry point. Run the server with:
    uvicorn main:app --reload

Then try it, e.g.:
    curl -X POST localhost:8000/ingest -H "Content-Type: application/json" \
         -d '{"data_dir": "./data"}'
    curl -X POST localhost:8000/query -H "Content-Type: application/json" \
         -d '{"question": "What is an escalation?"}'

Or open http://localhost:8000/docs for FastAPI's auto-generated interactive
docs (built entirely from the type hints and Pydantic models you write here
and in schemas.py — no extra work required to get that page).

TODO:
- app = FastAPI()

- @app.post("/ingest", response_model=IngestResponse)
  def ingest(request: IngestRequest, pipeline: IngestionPipeline = Depends(get_ingestion_pipeline)):
      call pipeline.ingest(request.data_dir), shape whatever it returns (see
      the note in schemas.py about IngestionPipeline needing to return
      something now) into an IngestResponse

- @app.post("/query", response_model=QueryResponse)
  def query(request: QueryRequest, pipeline: RetrievalPipeline = Depends(get_retrieval_pipeline)):
      call pipeline.ask(request.question, request.top_k) — it returns a dict
      shaped like {"answer": ..., "documents": [[...]], "metadatas": [[...]],
      "distances": [[...]], ...}. Zip documents[0]/metadatas[0]/distances[0]
      together into a list of SourceChunk, same information Phase 1/2 printed
      to the terminal, just structured now instead of printed.

Both endpoint functions should be thin: validate nothing themselves (Pydantic
already did that), just call the pipeline and reshape its result into the
response model. All the actual RAG logic still lives in rag/pipeline.py.
"""

from fastapi import FastAPI, Depends
from httpx import request
from schemas import IngestRequest, QueryRequest, QueryResponse, SourceChunk
from rag.pipeline import RetrievalPipeline
from dependencies import get_retrieval_pipeline

from celery.result import AsyncResult
from rag.tasks.celery_app import celery_app
from rag.tasks.ingestion_task import ingest_task
from schemas import IngestTaskResponse, IngestStatusResponse

app = FastAPI()


# --- Phase 8 addition ---
# /ingest no longer calls IngestionPipeline directly (that happened inline,
# in the request, which is exactly what this phase moves away from) — it
# enqueues a Celery task and returns right away. The actual ingestion runs in
# the separate worker process (taskrun.sh), whenever it gets to it.
#
# TODO:
# from celery.result import AsyncResult
# from rag.tasks.celery_app import celery_app
# from rag.tasks.ingestion_task import ingest_task
# from schemas import IngestTaskResponse, IngestStatusResponse
#
# @app.post("/ingest", response_model=IngestTaskResponse)
# def ingest(request: IngestRequest):
#     task = ingest_task.delay(request.data_dir)
#     return IngestTaskResponse(task_id=task.id, status="queued")
#
# @app.get("/ingest-status/{task_id}", response_model=IngestStatusResponse)
# def ingest_status(task_id: str):
#     result = AsyncResult(task_id, app=celery_app)
#     return IngestStatusResponse(
#         task_id=task_id,
#         status=result.status,
#         result=result.result if result.successful() else None,
#     )
#
# Note: result.result holds whatever ingest_task() returned (the
# {"chunks_ingested": N} dict) only once the task has actually finished —
# before that, it's None and status will be PENDING or STARTED.


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest, pipeline: RetrievalPipeline = Depends(get_retrieval_pipeline)):
    result = pipeline.ask(request.question, request.top_k, mode=request.mode, rerank=request.rerank)  # TODO: was missing rerank=
    sources = [
        SourceChunk(
            source=meta["source"],
            chunk_index=meta["chunk_index"],
            distance=dist,
            text=doc,
        )
        for doc, meta, dist in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]
    return QueryResponse(answer=result["llm_response"], sources=sources)

@app.post("/ingest", response_model=IngestTaskResponse)
def ingest(request: IngestRequest):
    task = ingest_task.delay(request.data_dir)
    return IngestTaskResponse(task_id=task.id, status="queued")

@app.get("/ingest-status/{task_id}", response_model=IngestStatusResponse)
def ingest_status(task_id: str):
    result = AsyncResult(task_id, app=celery_app)
    return IngestStatusResponse(
        task_id=task_id,
        status=result.status,
        result=result.result if result.successful() else None,
    )