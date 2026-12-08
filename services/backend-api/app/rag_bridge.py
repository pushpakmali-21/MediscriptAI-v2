"""
Bridge between backend-api and the local RAG store.
Queries the RAG HTTP service if running, and falls back directly to the
persisted local FAISS store (`data/vector_store`) when running standalone.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

import httpx

from schemas.rag import RetrievedContextChunk
from schemas.report import GlossaryTermExplanation
from services.common.auth import internal_auth_headers

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAG_SERVICE_URL = os.environ.get("RAG_SERVICE_URL", "http://rag:8003")

_DIRECT_STORE: Any = None


def _get_direct_faiss_store() -> Any:
    """Lazily open the persisted FAISS vector store in-process as offline fallback."""
    global _DIRECT_STORE
    if _DIRECT_STORE is not None:
        return _DIRECT_STORE

    store_dir = Path(
        os.environ.get("RAG_STORE_PATH", str(PROJECT_ROOT / "data" / "vector_store"))
    )
    if not (store_dir / "index.faiss").exists():
        return None

    rag_root = str(PROJECT_ROOT / "services" / "rag")
    if rag_root not in sys.path:
        sys.path.insert(0, rag_root)

    try:
        from services.rag.app.vector_store import get_vector_store

        _DIRECT_STORE = get_vector_store()
        return _DIRECT_STORE
    except (ImportError, RuntimeError, OSError) as exc:
        logger.warning("Direct FAISS fallback unavailable: %s", exc)
        return None


async def retrieve_chunks(
    query: str,
    terms: list[str] | None = None,
    filters: dict[str, Any] | None = None,
    top_k: int = 8,
    min_score: float = 0.35,
) -> list[dict[str, Any]]:
    """Retrieve relevant chunks via RAG HTTP service or direct local FAISS store."""
    payload = {
        "query": query,
        "terms": terms or [],
        "filters": filters,
        "top_k": top_k,
        "min_score": min_score,
    }
    try:
        timeout = httpx.Timeout(8.0, connect=1.5)
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                f"{RAG_SERVICE_URL}/retrieve",
                json=payload,
                headers=internal_auth_headers(),
            )
            if resp.status_code == 200:
                return resp.json().get("results", [])
    except httpx.RequestError:
        pass

    store = _get_direct_faiss_store()
    if store is None:
        return []

    try:
        raw_hits = store.retrieve(
            query=query,
            filters=filters,
            top_k=top_k,
            terms=terms,
        )
        return [r for r in raw_hits if float(r.get("score", 0.0)) >= min_score]
    except (httpx.HTTPError, ValueError, RuntimeError, OSError) as exc:
        logger.warning("Direct FAISS retrieve failed: %s", exc)
        return []


async def delete_document_vectors(doc_id: str) -> int:
    """Delete any vector store entries associated with a deleted document ID."""
    if not doc_id:
        return 0
    try:
        timeout = httpx.Timeout(5.0, connect=1.5)
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.delete(
                f"{RAG_SERVICE_URL}/documents/{doc_id}",
                headers=internal_auth_headers(),
            )
            if resp.status_code == 200:
                return int(resp.json().get("removed_chunks", 0))
    except httpx.RequestError:
        pass

    store = _get_direct_faiss_store()
    if store is None:
        return 0
    try:
        return int(store.delete_by_document(doc_id))
    except (RuntimeError, ValueError, OSError) as exc:
        logger.warning("Direct FAISS delete_by_document failed: %s", exc)
        return 0


def format_rag_results(
    results: list[dict[str, Any]],
    report_text: str = "",
) -> tuple[str, list[RetrievedContextChunk], list[GlossaryTermExplanation]]:
    """
    Convert raw RAG hits into:
      1. Grounded prompt context string with numbered source labels
      2. RetrievedContextChunk list for API citations
      3. GlossaryTermExplanation list for interactive UI term cards
    """
    deduped: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in results:
        cid = str(item.get("id") or item.get("text", "")[:60])
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        deduped.append(item)

    prompt_lines: list[str] = []
    citations: list[RetrievedContextChunk] = []
    glossary: list[GlossaryTermExplanation] = []
    seen_glossary_terms: set[str] = set()
    report_lower = report_text.lower()

    for idx, item in enumerate(deduped, start=1):
        meta = item.get("metadata") or {}
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        source_title = str(
            meta.get("source_title")
            or meta.get("source")
            or "Local Medical Knowledge Base"
        )
        source_url = meta.get("source_url")
        score = min(1.0, max(0.0, float(item.get("score", 0.0))))
        chunk_id = str(item.get("id") or f"chunk-{idx}")
        term = str(meta.get("term") or source_title)
        domain = str(meta.get("domain") or "general_medical")

        prompt_lines.append(f"[Source {idx} — {source_title}]: {text}")
        citations.append(
            RetrievedContextChunk(
                chunk_id=chunk_id,
                source_title=source_title,
                source_url=source_url,
                content=text,
                relevance_score=score,
            )
        )

        # Find matching context snippet inside report if applicable
        context_line = None
        if report_text:
            candidates = [term, *(meta.get("aliases") or [])]
            for cand in candidates:
                c_str = str(cand).strip()
                if len(c_str) >= 2 and c_str.lower() in report_lower:
                    pos = report_lower.find(c_str.lower())
                    start = max(0, pos - 40)
                    end = min(len(report_text), pos + len(c_str) + 80)
                    context_line = report_text[start:end].replace("\n", " ").strip()
                    break

        term_key = term.lower().strip()
        if term_key not in seen_glossary_terms:
            seen_glossary_terms.add(term_key)
            glossary.append(
                GlossaryTermExplanation(
                    term=term,
                    domain=domain,
                    plain_explanation=text,
                    context_in_report=context_line,
                    source_title=source_title,
                    source_url=source_url,
                    relevance_score=score,
                )
            )

    return "\n\n".join(prompt_lines), citations, glossary
