"""
The actual background job. This function runs in a completely SEPARATE
PROCESS — the Celery worker (started via `celery -A rag.tasks.celery_app
worker --loglevel=info` in its own terminal, see taskrun.sh) — not inside the
FastAPI server process at all. That's the whole point of this phase: the
/ingest endpoint can return almost instantly, because the real chunking/
embedding/inserting work happens somewhere else, on its own schedule, and
main.py never has to wait for it.

Because this is a separate process, FastAPI's Depends() doesn't apply here —
Depends() only means something while FastAPI is handling a request.
get_embedding_provider()/get_vector_store() in dependencies.py are just plain
Python functions underneath that Depends() wrapper, though — nothing stops
you from calling them directly, here, like any other function.

TODO:
- from rag.tasks.celery_app import celery_app
- from dependencies import get_embedding_provider, get_vector_store
- from rag.pipeline import IngestionPipeline

- @celery_app.task(bind=True)
  def ingest_task(self, data_dir: str) -> dict:
      embedding_provider = get_embedding_provider()
      vector_store = get_vector_store()
      (note: this worker process gets its OWN @lru_cache'd instances —
      completely separate objects from whatever the FastAPI server process
      constructed. That's fine: both sides ultimately talk to the same
      external Milvus/Redis, they just don't share Python objects, since
      they're different processes.)

      pipeline = IngestionPipeline(embedding_provider, vector_store)
      pipeline.ingest(data_dir)

      return {"chunks_ingested": vector_store.count()}
      (whatever this function returns becomes available later through
      AsyncResult(task_id).result, once the task finishes — that's what
      main.py's new /ingest-status endpoint reads)

Run the worker that actually executes this from PHASE-8/ (so `rag`/
`dependencies` resolve the same way they do for uvicorn):
    celery -A rag.tasks.celery_app worker --loglevel=info
"""






from rag.tasks.celery_app import celery_app
from dependencies import get_embedding_provider, get_vector_store
from rag.pipeline import IngestionPipeline



@celery_app.task(bind=True)
def ingest_task(self, data_dir: str) -> dict:
    embedding_provider = get_embedding_provider()
    vector_store = get_vector_store()
    
    pipeline = IngestionPipeline(embedding_provider=embedding_provider, vector_store=vector_store)
    pipeline.ingest(data_dir=data_dir)
    
    return {"chunk_ingested":vector_store.count()}