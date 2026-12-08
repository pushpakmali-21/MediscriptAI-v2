"""FastAPI service exposing persistent local medical RAG ingestion and retrieval."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, status
from pydantic import BaseModel

from services.common.auth import (
    get_admin_api_token,
    require_admin_auth,
    require_internal_auth,
    require_reset_enabled,
)

from .vector_store import (
    DEFAULT_STORE_PATH,
    VectorStore,
    get_domain_min_score,
    get_vector_store,
)

logger = logging.getLogger(__name__)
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

AUDITED_ADMIN_PATHS = {"/ingest", "/stats", "/reset"}


def _get_audit_log_path() -> Path:
    explicit = os.environ.get("RAG_AUDIT_LOG_PATH", "").strip()
    if explicit:
        return Path(explicit)
    if vector_store is not None and hasattr(vector_store, "store_path"):
        return Path(vector_store.store_path) / "audit_log.jsonl"
    base = Path(os.environ.get("RAG_STORE_PATH", DEFAULT_STORE_PATH))
    return base / "audit_log.jsonl"


def _read_kb_snapshot() -> tuple[str | None, int]:
    """Read current kb_version and chunk count safely for audit trails."""
    if vector_store is not None:
        try:
            st = vector_store.stats()
            return st.get("kb_version"), int(st.get("total_chunks") or 0)
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.debug("Unable to read active vector store stats for audit: %s", exc)
    meta_file = (
        Path(os.environ.get("RAG_STORE_PATH", DEFAULT_STORE_PATH)) / "chunks.json"
    )
    if meta_file.is_file():
        try:
            payload = json.loads(meta_file.read_text(encoding="utf-8"))
            return payload.get("kb_version"), int(
                payload.get("count") or len(payload.get("chunks") or [])
            )
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            logger.debug("Unable to read chunks.json snapshot for audit: %s", exc)
    return None, 0


def _identify_audit_actor(request: Request) -> str:
    auth = request.headers.get("authorization", "").strip()
    if not auth:
        return "anonymous"
    parts = auth.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        return "malformed_auth"
    token = parts[1].strip()
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:8]
    expected = get_admin_api_token()
    if expected and hmac.compare_digest(
        token.encode("utf-8"), expected.encode("utf-8")
    ):
        return f"admin:{digest}"
    return f"unauthorized:{digest}"


def _write_audit_entry(entry: dict[str, Any]) -> None:
    log_path = _get_audit_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    logger.info("RAG_AUDIT %s", json.dumps(entry, sort_keys=True))


@app.middleware("http")
async def admin_audit_middleware(request: Request, call_next):
    if request.url.path not in AUDITED_ADMIN_PATHS:
        return await call_next(request)

    kb_before, count_before = _read_kb_snapshot()
    actor = _identify_audit_actor(request)
    client_host = request.client.host if request.client else "unknown"

    response = await call_next(request)

    kb_after, count_after = _read_kb_snapshot()
    counts = getattr(request.state, "audit_counts", None)
    if not isinstance(counts, dict):
        counts = {"chunks_before": count_before, "chunks_after": count_after}

    entry = {
        "who": actor,
        "client_host": client_host,
        "when": datetime.now(timezone.utc).isoformat(),
        "action": f"{request.method} {request.url.path}",
        "status_code": response.status_code,
        "outcome": "allowed" if response.status_code < 400 else "rejected",
        "kb_version_before": kb_before,
        "kb_version_after": kb_after,
        "counts": counts,
    }
    _write_audit_entry(entry)
    return response


@app.get("/health")
def health_check() -> dict[str, Any]:
    store = ensure_vector_store()
    stats = store.stats()
    return {
        "service": "rag",
        "status": "healthy",
        "chunks_indexed": stats.get("total_chunks", 0),
        "embed_model": stats.get("embed_model"),
        "kb_version": stats.get("kb_version"),
    }


@app.get("/stats", dependencies=[Depends(require_admin_auth)])
def get_stats(request: Request) -> dict[str, Any]:
    st = ensure_vector_store().stats()
    request.state.audit_counts = {"total_chunks": int(st.get("total_chunks") or 0)}
    return st


@app.get("/audit-log", dependencies=[Depends(require_admin_auth)])
def get_audit_log(limit: int = 100) -> dict[str, Any]:
    log_path = _get_audit_log_path()
    if not log_path.is_file():
        return {"entries": [], "count": 0}
    lines = [
        line.strip()
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sliced = lines[-max(1, min(limit, 1000)) :]
    entries = [json.loads(line) for line in sliced]
    return {"entries": entries, "count": len(entries)}


@app.post(
    "/reset",
    dependencies=[Depends(require_reset_enabled), Depends(require_admin_auth)],
)
def reset_store(request: Request) -> dict[str, str]:
    client_host = request.client.host if request.client else "unknown"
    logger.warning("Authorized /reset executed from %s", client_host)
    store = ensure_vector_store()
    before_count = int(store.stats().get("total_chunks") or 0)
    store.reset()
    request.state.audit_counts = {
        "deleted_chunks": before_count,
        "total_chunks": 0,
    }
    return {"status": "reset"}


class IngestRequest(BaseModel):
    chunks: list[dict[str, Any]]
    kb_version: str | None = None
    kb_content_hash: str | None = None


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
    kb_version: str | None = None


@app.post("/ingest", dependencies=[Depends(require_admin_auth)])
def ingest_documents(req: IngestRequest, request: Request) -> dict[str, Any]:
    try:
        store = ensure_vector_store()
        added = store.ingest(
            req.chunks,
            kb_version=req.kb_version,
            kb_content_hash=req.kb_content_hash,
        )
        st = store.stats()
        skipped = max(0, len(req.chunks) - added)
        total = int(st.get("total_chunks") or 0)
        request.state.audit_counts = {
            "received": len(req.chunks),
            "ingested": added,
            "skipped": skipped,
            "total_chunks": total,
        }
        return {
            "status": "success",
            "received_count": len(req.chunks),
            "ingested": added,
            "ingested_count": added,
            "skipped": skipped,
            "total_chunks": total,
            "kb_version": st.get("kb_version"),
            "kb_content_hash": st.get("kb_content_hash"),
        }
    except (ValueError, TypeError, RuntimeError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to ingest: {exc!s}",
        ) from exc


@app.post(
    "/retrieve",
    response_model=RetrieveResponse,
    dependencies=[Depends(require_internal_auth)],
)
def retrieve_documents(req: RetrieveRequest) -> RetrieveResponse:
    try:
        store = ensure_vector_store()
        results = store.retrieve(
            query=req.query,
            filters=req.filters,
            top_k=req.top_k or 5,
            terms=req.terms,
            min_score=req.min_score,
        )
        filtered: list[dict[str, Any]] = []
        for item in results:
            meta = item.get("metadata") or {}
            threshold = (
                req.min_score
                if req.min_score is not None
                else get_domain_min_score(meta.get("domain"))
            )
            if float(item.get("score", 0.0)) >= threshold:
                filtered.append(item)

        kb_version = store.stats().get("kb_version")
        if not filtered:
            return RetrieveResponse(
                results=[],
                status="empty",
                reason="no_trusted_source",
                kb_version=kb_version,
            )
        return RetrieveResponse(
            results=filtered, status="success", kb_version=kb_version
        )
    except (ValueError, TypeError, RuntimeError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve: {exc!s}",
        ) from exc


@app.delete("/documents/{doc_id}", dependencies=[Depends(require_internal_auth)])
def delete_document_vectors(doc_id: str) -> dict[str, Any]:
    removed = ensure_vector_store().delete_by_document(doc_id)
    return {"status": "deleted", "document_id": doc_id, "removed_chunks": removed}
