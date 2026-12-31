#!/bin/bash
# Starts the Celery worker that actually executes ingestion tasks. Run this
# in its own terminal, alongside `uvicorn main:app --reload` in another —
# they're two separate processes that both need to be running.
celery -A rag.tasks.celery_app worker --loglevel=info
