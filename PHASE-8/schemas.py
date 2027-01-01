"""
Pydantic models define the HTTP request/response contracts. FastAPI uses these
for two things automatically: rejecting malformed requests before your endpoint
code even runs (e.g. a missing "question" field becomes a 422 response, not a
KeyError deep in your code), and serializing whatever you return into JSON that
matches a documented shape (visible at /docs).

TODO — define these as pydantic.BaseModel subclasses:

IngestRequest
    data_dir: str

IngestResponse
    status: str             # e.g. "ingested" or "skipped" (mirrors the two
                             # branches already in IngestionPipeline.ingest())
    chunks_ingested: int

QueryRequest
    question: str
    top_k: int = TOP_K      # import TOP_K from rag.config as the default, but
                             # let a caller override it per-request

SourceChunk                 # one retrieved chunk — this is what each entry in
                             # QueryResponse.sources below will be
    source: str
    chunk_index: int
    distance: float
    text: str

QueryResponse
    answer: str
    sources: list[SourceChunk]

Note: IngestionPipeline.ingest() currently returns None and only prints status
to stdout (that was fine for a CLI). For IngestResponse to carry real data,
you'll likely need to change ingest() to return something — e.g. a dict or a
tuple of (status, chunk_count) — rather than just printing. That's an expected
adjustment this phase calls for, not a bug to go hunting for.
"""

from pydantic import BaseModel
from rag.config import TOP_K


class IngestRequest(BaseModel):
    data_dir: str


class IngestResponse(BaseModel):
    status: str
    chunks_ingested: int

# --- Phase 8 addition ---
# POST /ingest no longer does the work itself — it enqueues a Celery task and
# returns almost immediately, so IngestResponse's shape above (which assumes
# chunks_ingested is already known) no longer fits that endpoint. It's kept
# here for reference/comparison; the two new models below are what /ingest
# and the new /ingest-status/{task_id} actually return.
#
# TODO:
#
# IngestTaskResponse            # returned immediately by POST /ingest
#     task_id: str
#     status: str                # e.g. "queued"
#
# IngestStatusResponse          # returned by GET /ingest-status/{task_id}
#     task_id: str
#     status: str                # Celery's own state: PENDING | STARTED | SUCCESS | FAILURE
#     result: dict | None = None  # populated once status == SUCCESS,
#                                  # e.g. {"chunks_ingested": 7} — whatever
#                                  # ingest_task() returned

class IngestTaskResponse(BaseModel):
    task_id: str
    status: str

class IngestStatusResponse(BaseModel):
    task_id: str
    status: str
    result: dict | None = None
    
class QueryRequest(BaseModel):
    question: str
    top_k: int = TOP_K
    mode: str = "vector"     # "vector" | "keyword" | "hybrid",
                             # passed straight through to RetrievalPipeline.ask()
    rerank: bool = False     # TODO: add this field — only has an effect when
                             # mode="hybrid" (see rag/pipeline.py); also passed
                             # straight through to RetrievalPipeline.ask()


class SourceChunk(BaseModel):
    source: str
    chunk_index: int
    distance: float
    text: str

class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]