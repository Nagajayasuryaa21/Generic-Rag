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
from schemas import IngestRequest, IngestResponse, QueryRequest, QueryResponse, SourceChunk
from rag.pipeline import IngestionPipeline, RetrievalPipeline
from dependencies import get_ingestion_pipeline, get_retrieval_pipeline


app = FastAPI()


@app.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest, pipeline: IngestionPipeline = Depends(get_ingestion_pipeline)):
    pipeline.ingest(request.data_dir)
    return IngestResponse(status="success", chunks_ingested=pipeline.vector_store.count())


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
