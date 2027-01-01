"""
The Celery "app" is the central object every other piece refers to: it knows
how to connect to the broker (Redis DB#0 — where queued tasks wait for a
worker to pick them up) and the result backend (Redis DB#1 — where a
finished task's return value gets stored so something else, like
/ingest-status, can read it back later). Task definitions register
themselves against this app; main.py enqueues work through it; the worker
process (started separately, see taskrun.sh) consumes from it.

TODO:
- from celery import Celery
- from rag.config import CELERY_BROKER_URL, CELERY_BACKEND_URL
- celery_app = Celery("rag_tasks", broker=CELERY_BROKER_URL, backend=CELERY_BACKEND_URL)
- celery_app.conf.update(task_track_started=True)
  (without this, a task that's actively running still reports back as
  "PENDING" rather than "STARTED" — not wrong, just less useful for
  /ingest-status to show)
"""




from celery import Celery
from rag.config import CELERY_BROKER_URL, CELERY_BACKEND_URL

celery_app = Celery(
    "rag_tasks",
    broker=CELERY_BROKER_URL,
    backend=CELERY_BACKEND_URL,
    # Tasks register themselves via @celery_app.task(...) when their module
    # gets imported — but `celery -A rag.tasks.celery_app worker` only ever
    # imports THIS file, never rag/tasks/ingestion_task.py on its own. Without
    # `include` here, ingest_task would silently never show up in the
    # worker's task list, and .delay() on it would fail at runtime.
    include=["rag.tasks.ingestion_task"],
)
celery_app.conf.update(task_track_started=True)
