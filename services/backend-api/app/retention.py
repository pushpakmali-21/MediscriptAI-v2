"""
Retention purge job and optional nightly background scheduler for D2 compliance.
Removes expired documents, chat messages, refresh tokens, and associated caches/vectors.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any

import httpx

from .cache import DocumentCache, get_cache
from .database import Database, get_db

logger = logging.getLogger(__name__)


async def purge_expired_records(
    db: Database | None = None,
    cache: DocumentCache | None = None,
    *,
    delete_vectors_fn: Callable[[str], Awaitable[int]] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Delete records past retention cutoff and clean up cache/vector artifacts."""
    database = db or get_db()
    doc_cache = cache or get_cache()

    summary = database.purge_expired(now=now)
    expired_doc_ids: list[str] = summary.get("expired_document_ids", [])

    cache_removed = 0
    vectors_removed = 0
    for doc_id in expired_doc_ids:
        cache_removed += doc_cache.delete_document_cache(doc_id)
        if delete_vectors_fn is not None:
            try:
                vectors_removed += int(await delete_vectors_fn(doc_id))
            except (httpx.HTTPError, OSError, RuntimeError, ValueError) as exc:
                logger.warning(
                    "Failed to delete vectors for expired doc %s: %s", doc_id, exc
                )

    result = {
        "deleted_documents": int(summary.get("deleted_documents", 0)),
        "deleted_chat_messages": int(summary.get("deleted_chat_messages", 0)),
        "deleted_refresh_tokens": int(summary.get("deleted_refresh_tokens", 0)),
        "cache_entries_removed": cache_removed,
        "vector_chunks_removed": vectors_removed,
    }
    logger.info("Retention purge completed: %s", result)
    return result


async def nightly_retention_loop(
    delete_vectors_fn: Callable[[str], Awaitable[int]] | None = None,
) -> None:
    """Periodic retention purge loop (default: every 24h)."""
    interval_seconds = int(os.environ.get("RETENTION_INTERVAL_SECONDS", "86400"))
    while True:
        try:
            await purge_expired_records(delete_vectors_fn=delete_vectors_fn)
        except asyncio.CancelledError:
            raise
        except (httpx.HTTPError, OSError, RuntimeError, ValueError) as exc:
            logger.error("Nightly retention job error: %s", exc)
        await asyncio.sleep(interval_seconds)


def main() -> None:
    from .rag_bridge import delete_document_vectors

    summary = asyncio.run(
        purge_expired_records(delete_vectors_fn=delete_document_vectors)
    )
    print(f"Retention purge complete: {summary}")


if __name__ == "__main__":
    main()
