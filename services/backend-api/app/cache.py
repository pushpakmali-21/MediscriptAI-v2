"""Document-scoped cache abstraction (Redis when configured, in-memory fallback)."""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from redis.exceptions import RedisError

logger = logging.getLogger(__name__)


class DocumentCache:
    """Cache tied to document/user scopes so deletion can purge every cache entry cleanly."""

    def __init__(self, redis_url: str | None = None) -> None:
        self.redis_url = (
            redis_url if redis_url is not None else os.environ.get("REDIS_URL", "")
        ).strip()
        self._memory: dict[str, str] = {}
        self._redis: Any = None
        if self.redis_url:
            try:
                import redis

                client = redis.Redis.from_url(
                    self.redis_url,
                    decode_responses=True,
                    socket_connect_timeout=1.5,
                    socket_timeout=1.5,
                )
                client.ping()
                self._redis = client
            except (RedisError, OSError, ImportError) as exc:
                logger.warning(
                    "Redis unavailable (%s); using in-memory cache fallback.", exc
                )
                self._redis = None

    @staticmethod
    def _doc_key(doc_id: str, suffix: str = "summary") -> str:
        return f"doc:{doc_id}:{suffix}"

    def set_doc_entry(
        self,
        doc_id: str,
        value: Any,
        *,
        suffix: str = "summary",
        ttl_seconds: int = 3600,
    ) -> None:
        key = self._doc_key(doc_id, suffix)
        payload = json.dumps(value, ensure_ascii=False)
        if self._redis is not None:
            try:
                self._redis.setex(key, ttl_seconds, payload)
                return
            except (RedisError, OSError) as exc:
                logger.warning("Redis setex failed: %s", exc)
        self._memory[key] = payload

    def get_doc_entry(self, doc_id: str, suffix: str = "summary") -> Any | None:
        key = self._doc_key(doc_id, suffix)
        raw: str | None = None
        if self._redis is not None:
            try:
                raw = self._redis.get(key)
            except (RedisError, OSError) as exc:
                logger.warning("Redis get failed: %s", exc)
                raw = None
        else:
            raw = self._memory.get(key)
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    def delete_document_cache(self, doc_id: str) -> int:
        if not doc_id:
            return 0
        prefix = f"doc:{doc_id}:"
        removed = 0
        if self._redis is not None:
            try:
                keys = list(self._redis.scan_iter(match=f"{prefix}*"))
                if keys:
                    removed += int(self._redis.delete(*keys))
            except (RedisError, OSError) as exc:
                logger.warning("Redis delete_document_cache failed: %s", exc)
        mem_keys = [k for k in list(self._memory) if k.startswith(prefix)]
        for k in mem_keys:
            self._memory.pop(k, None)
            removed += 1
        return removed

    def list_document_keys(self, doc_id: str) -> list[str]:
        prefix = f"doc:{doc_id}:"
        if self._redis is not None:
            try:
                return [str(k) for k in self._redis.scan_iter(match=f"{prefix}*")]
            except (RedisError, OSError) as exc:
                logger.warning("Redis scan_iter failed: %s", exc)
        return [k for k in self._memory if k.startswith(prefix)]


_CACHE_INSTANCE: DocumentCache | None = None


def get_cache() -> DocumentCache:
    global _CACHE_INSTANCE
    if _CACHE_INSTANCE is None:
        _CACHE_INSTANCE = DocumentCache()
    return _CACHE_INSTANCE


def set_cache_for_tests(cache: DocumentCache | None) -> None:
    global _CACHE_INSTANCE
    _CACHE_INSTANCE = cache
