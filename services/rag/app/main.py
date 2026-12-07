"""FastAPI service exposing persistent local medical RAG ingestion and retrieval."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel

from .vector_store import VectorStore, get_vector_store

vector_store: VectorStore | None = None


def ensure_vector_store() -> VectorStore:
    """Lazily initialize the vector store so ASGI test clients also work."""
    global vector_store
    if vector_store is None:
        vector_store = get_vector_store()
    return vector_store


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_vector_store()
    yield


app = FastAPI(title="RAG Service", lifespan=lifespan)


@app.get("/health")
def health_check() -> dict[str, Any]:
    store = ensure_vector_store()
    stats = store.stats()
    return {
        "service": "rag",
        "status": "healthy",
        "chunks_indexed": stats.get("total_chunks", 0),
        "embed_model": stats.get("embed_model"),
    }


@app.get("/stats")
def get_stats() -> dict[str, Any]:
    return ensure_vector_store().stats()


@app.post("/reset")
def reset_store() -> dict[str, str]:
    ensure_vector_store().reset()
    return {"status": "reset"}


class IngestRequest(BaseModel):
    chunks: list[dict[str, Any]]


class RetrieveRequest(BaseModel):
    query: str = ""
    filters: dict[str, Any] | None = None
    top_k: int | None = 5
    terms: list[str] | None = None
    min_score: float | None = None


class RetrieveResponse(BaseModel):
    results: list[dict[str, Any]]
    status: str
    reason: str | None = None


@app.post("/ingest")
def ingest_documents(req: IngestRequest) -> dict[str, Any]:
    try:
        added = ensure_vector_store().ingest(req.chunks)
        return {
            "status": "success",
            "received_count": len(req.chunks),
            "ingested_count": added,
        }
    except (ValueError, TypeError, RuntimeError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to ingest: {exc!s}",
        ) from exc


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve_documents(req: RetrieveRequest) -> RetrieveResponse:
    try:
        store = ensure_vector_store()
        results = store.retrieve(
            query=req.query,
            filters=req.filters,
            top_k=req.top_k or 5,
            terms=req.terms,
        )
        default_min = float(os.environ.get("MIN_RETRIEVAL_SCORE", "0.35"))
        min_score = req.min_score if req.min_score is not None else default_min
        filtered = [r for r in results if float(r.get("score", 0.0)) >= min_score]

        if not filtered:
            return RetrieveResponse(
                results=[],
                status="empty",
                reason="no_trusted_source",
            )
        return RetrieveResponse(results=filtered, status="success")
    except (ValueError, TypeError, RuntimeError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve: {exc!s}",
        ) from exc
