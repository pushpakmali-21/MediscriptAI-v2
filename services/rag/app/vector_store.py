"""Persistent hybrid vector store (FAISS + exact medical term index, or Qdrant)."""

from __future__ import annotations

import json
import os
import re
import uuid
from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from .embeddings import EmbeddingProvider, get_embedding_provider

DEFAULT_STORE_PATH = str(Path(__file__).resolve().parents[3] / "data" / "vector_store")

DEFAULT_MIN_RETRIEVAL_SCORE = float(os.environ.get("MIN_RETRIEVAL_SCORE", "0.50"))

# Empirically calibrated per domain using eval/run_rag_eval.py (--tune-thresholds)
# against nomic-embed-text cosine similarities and out-of-domain negative distractors.
DEFAULT_DOMAIN_MIN_SCORES: dict[str, float] = {
    "oncology_pathology": 0.60,
    "lab_test": 0.60,
    "radiology": 0.60,
    "medication": 0.50,
    "shorthand": 0.50,
    "general_medical": 0.52,
}


def get_domain_min_scores() -> dict[str, float]:
    """Load per-domain minimum retrieval thresholds with optional env JSON override."""
    scores = dict(DEFAULT_DOMAIN_MIN_SCORES)
    raw = os.environ.get("DOMAIN_MIN_RETRIEVAL_SCORE", "").strip()
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                for key, val in parsed.items():
                    scores[str(key).strip().lower()] = float(val)
        except (ValueError, TypeError):
            pass
    return scores


def get_domain_min_score(domain: str | None) -> float:
    """Return calibrated minimum cosine score for a corpus domain."""
    if not domain:
        return DEFAULT_MIN_RETRIEVAL_SCORE
    return get_domain_min_scores().get(
        domain.strip().lower(), DEFAULT_MIN_RETRIEVAL_SCORE
    )


def _normalize_term(value: str) -> str:
    """Normalize medical terms and abbreviations for case-insensitive matching."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9/+.-]+", " ", value.lower())).strip()


class VectorStore(ABC):
    """Abstract interface for RAG vector retrieval."""

    @abstractmethod
    def ingest(
        self,
        chunks: list[dict[str, Any]],
        *,
        kb_version: str | None = None,
        kb_content_hash: str | None = None,
    ) -> int:
        """Ingest chunks into the store and return count newly added/updated."""

    @abstractmethod
    def retrieve(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
        terms: list[str] | None = None,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve top_k chunks matching the query and/or explicit medical terms."""

    @abstractmethod
    def stats(self) -> dict[str, Any]:
        """Return index statistics."""

    @abstractmethod
    def reset(self) -> None:
        """Clear all stored vectors and chunks."""

    @abstractmethod
    def delete_by_document(self, doc_id: str) -> int:
        """Remove any vector entries tied to a specific document ID."""


class FaissVectorStore(VectorStore):
    """
    Disk-persisted FAISS cosine-similarity vector store paired with
    an inverted medical-term/alias lookup index for exact acronym recall.
    """

    def __init__(
        self,
        embedding_provider: EmbeddingProvider | None = None,
        store_path: str | None = None,
    ) -> None:
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        import faiss

        self.faiss = faiss
        self.embedder = embedding_provider or get_embedding_provider()
        self.store_path = Path(
            store_path or os.environ.get("RAG_STORE_PATH", DEFAULT_STORE_PATH)
        )
        self.index_file = self.store_path / "index.faiss"
        self.meta_file = self.store_path / "chunks.json"

        self.chunks: list[dict[str, Any]] = []
        self.index: Any = None
        self.kb_version: str | None = None
        self.kb_content_hash: str | None = None
        self._id_to_pos: dict[str, int] = {}
        self._term_to_positions: dict[str, list[int]] = {}
        self._load_from_disk()

    def _rebuild_lookups(self) -> None:
        self._id_to_pos = {}
        self._term_to_positions = {}
        for pos, chunk in enumerate(self.chunks):
            chunk_id = str(chunk.get("id") or pos)
            self._id_to_pos[chunk_id] = pos
            meta = chunk.get("metadata") or {}
            candidates: list[str] = []
            for key in ("term", "generic_name"):
                val = meta.get(key)
                if isinstance(val, str) and val.strip():
                    candidates.append(val)
            for list_key in ("aliases", "brand_names"):
                vals = meta.get(list_key)
                if isinstance(vals, list):
                    candidates.extend(str(v) for v in vals if v)
            for raw_term in candidates:
                norm = _normalize_term(raw_term)
                if norm:
                    self._term_to_positions.setdefault(norm, []).append(pos)

    def _cleanup_stale_temps(self) -> None:
        if not self.store_path.exists():
            return
        for tmp_path in self.store_path.glob("*.tmp"):
            tmp_path.unlink(missing_ok=True)

    def _load_from_disk(self) -> None:
        self._cleanup_stale_temps()
        if not self.index_file.exists() or not self.meta_file.exists():
            return
        with self.meta_file.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        saved_model = payload.get("embed_model")
        if saved_model and saved_model != self.embedder.model_name:
            raise RuntimeError(
                f"Stored vector index uses embedding model '{saved_model}', "
                f"but configured model is '{self.embedder.model_name}'. "
                "Reset and re-ingest the corpus."
            )
        self.kb_version = payload.get("kb_version")
        self.kb_content_hash = payload.get("kb_content_hash")
        self.chunks = payload.get("chunks", [])
        self.index = self.faiss.read_index(str(self.index_file))
        self._rebuild_lookups()

    def _save_to_disk(self) -> None:
        if self.index is None:
            return
        self.store_path.mkdir(parents=True, exist_ok=True)
        suffix = f".{os.getpid()}.tmp"
        tmp_index = self.store_path / f"index.faiss{suffix}"
        tmp_meta = self.store_path / f"chunks.json{suffix}"
        try:
            self.faiss.write_index(self.index, str(tmp_index))
            with tmp_index.open("rb") as f_idx:
                os.fsync(f_idx.fileno())
            with tmp_meta.open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "embed_model": self.embedder.model_name,
                        "dimension": int(self.index.d),
                        "kb_version": self.kb_version,
                        "kb_content_hash": self.kb_content_hash,
                        "count": len(self.chunks),
                        "chunks": self.chunks,
                    },
                    f,
                    ensure_ascii=False,
                )
                f.flush()
                os.fsync(f.fileno())
            tmp_index.replace(self.index_file)
            tmp_meta.replace(self.meta_file)
        except Exception:
            tmp_index.unlink(missing_ok=True)
            tmp_meta.unlink(missing_ok=True)
            raise

    @staticmethod
    def _matches_filters(chunk: dict[str, Any], filters: dict[str, Any] | None) -> bool:
        if not filters:
            return True
        meta = chunk.get("metadata") or {}
        for key, expected in filters.items():
            if key not in meta:
                return False
            actual = meta[key]
            if isinstance(expected, str):
                if isinstance(actual, list):
                    if not any(expected.lower() in str(x).lower() for x in actual):
                        return False
                elif expected.lower() not in str(actual).lower():
                    return False
            elif actual != expected:
                return False
        return True

    def ingest(
        self,
        chunks: list[dict[str, Any]],
        *,
        kb_version: str | None = None,
        kb_content_hash: str | None = None,
    ) -> int:
        if not chunks:
            return 0

        new_chunks: list[dict[str, Any]] = []
        seen_ids: set[str] = set(self._id_to_pos.keys())
        for raw_chunk in chunks:
            text = str(raw_chunk.get("text", "")).strip()
            if not text:
                continue
            raw_meta = dict(raw_chunk.get("metadata") or {})
            chunk_id = str(
                raw_chunk.get("id") or raw_meta.get("chunk_id") or uuid.uuid4()
            )
            if chunk_id in seen_ids:
                continue
            seen_ids.add(chunk_id)
            raw_meta.setdefault("chunk_id", chunk_id)
            if kb_version:
                raw_meta.setdefault("kb_version", kb_version)
            new_chunks.append(
                {
                    "id": chunk_id,
                    "text": text,
                    "metadata": raw_meta,
                }
            )

        if not new_chunks:
            if kb_version and kb_version != self.kb_version and self.chunks:
                self.kb_version = kb_version
                if kb_content_hash:
                    self.kb_content_hash = kb_content_hash
                self._save_to_disk()
            return 0

        texts = [c["text"] for c in new_chunks]
        embeddings = self.embedder.embed_documents(texts)
        if embeddings.size == 0:
            return 0

        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.faiss.normalize_L2(embeddings)
        dim = int(embeddings.shape[1])

        if self.index is None:
            self.index = self.faiss.IndexFlatIP(dim)
        elif int(self.index.d) != dim:
            raise RuntimeError(
                f"Embedding dimension mismatch: index expects {self.index.d}, got {dim}"
            )

        self.index.add(embeddings)
        self.chunks.extend(new_chunks)
        if kb_version:
            self.kb_version = kb_version
        if kb_content_hash:
            self.kb_content_hash = kb_content_hash
        self._rebuild_lookups()
        self._save_to_disk()
        return len(new_chunks)

    def sync_provenance(
        self,
        metadata_by_id: dict[str, dict[str, Any]],
        kb_version: str,
        kb_content_hash: str,
    ) -> int:
        """Backfill or refresh chunk provenance and kb_version atomically without re-embedding."""
        if self.index is None or not self.chunks:
            return 0
        updated = 0
        for chunk in self.chunks:
            cid = str(chunk.get("id") or "")
            meta = dict(chunk.get("metadata") or {})
            prev_ver = meta.get("kb_version")
            extra = metadata_by_id.get(cid)
            if extra:
                for key, val in extra.items():
                    if val is not None and (key not in meta or not meta[key]):
                        meta[key] = val
            meta["kb_version"] = kb_version
            if prev_ver != kb_version:
                updated += 1
            meta.setdefault("chunk_id", cid)
            chunk["metadata"] = meta
        self.kb_version = kb_version
        self.kb_content_hash = kb_content_hash
        self._rebuild_lookups()
        self._save_to_disk()
        return updated

    def _exact_term_hits(
        self,
        terms: list[str],
        filters: dict[str, Any] | None,
    ) -> list[tuple[int, float, str]]:
        """Return (chunk_pos, boost_score, matched_term) for exact/alias hits."""
        hits: list[tuple[int, float, str]] = []
        seen_pos: set[int] = set()
        for raw_term in terms:
            norm = _normalize_term(raw_term)
            if not norm:
                continue
            for pos in self._term_to_positions.get(norm, []):
                if pos in seen_pos:
                    continue
                if self._matches_filters(self.chunks[pos], filters):
                    seen_pos.add(pos)
                    hits.append((pos, 0.96, raw_term))
        return hits

    def retrieve(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
        terms: list[str] | None = None,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        if self.index is None or self.index.ntotal == 0:
            return []

        merged: dict[int, dict[str, Any]] = {}

        # 1. Exact / alias medical-term matches first
        lookup_terms = list(terms or [])
        if query.strip() and len(query.strip()) <= 64:
            lookup_terms.append(query.strip())
        for pos, score, matched_term in self._exact_term_hits(lookup_terms, filters):
            item = dict(self.chunks[pos])
            item["score"] = score
            item["match_type"] = f"exact_term:{matched_term}"
            item["kb_version"] = (item.get("metadata") or {}).get(
                "kb_version"
            ) or self.kb_version
            merged[pos] = item

        # 2. Dense vector similarity search (gracefully preserve exact hits if embedder unreachable)
        if query.strip():
            try:
                query_emb = self.embedder.embed_query(query).reshape(1, -1)
                query_emb = np.ascontiguousarray(query_emb, dtype=np.float32)
                self.faiss.normalize_L2(query_emb)

                k_fetch = min(max(top_k * 5, 25), int(self.index.ntotal))
                scores, indices = self.index.search(query_emb, k_fetch)
                for score, idx in zip(scores[0], indices[0], strict=False):
                    pos = int(idx)
                    if pos < 0 or pos >= len(self.chunks):
                        continue
                    chunk = self.chunks[pos]
                    if not self._matches_filters(chunk, filters):
                        continue
                    meta = chunk.get("metadata") or {}
                    float_score = float(score)
                    threshold = (
                        min_score
                        if min_score is not None
                        else get_domain_min_score(meta.get("domain"))
                    )
                    if float_score < threshold and pos not in merged:
                        continue
                    if pos in merged:
                        merged[pos]["score"] = max(
                            float(merged[pos]["score"]), float_score
                        )
                    else:
                        item = dict(chunk)
                        item["score"] = float_score
                        item["match_type"] = "semantic"
                        item["kb_version"] = meta.get("kb_version") or self.kb_version
                        merged[pos] = item
            except (httpx.HTTPError, OSError, RuntimeError, ValueError) as exc:
                import logging

                logging.getLogger(__name__).warning(
                    "Dense vector search skipped (using exact hits only): %s", exc
                )

        ranked = sorted(merged.values(), key=lambda x: x["score"], reverse=True)
        return ranked[:top_k]

    def stats(self) -> dict[str, Any]:
        domains = Counter(
            str((c.get("metadata") or {}).get("domain", "unspecified"))
            for c in self.chunks
        )
        sources = Counter(
            str((c.get("metadata") or {}).get("source", "unspecified"))
            for c in self.chunks
        )
        return {
            "store_type": "faiss",
            "store_path": str(self.store_path),
            "embed_model": self.embedder.model_name,
            "kb_version": self.kb_version,
            "kb_content_hash": self.kb_content_hash,
            "total_chunks": len(self.chunks),
            "indexed_terms": len(self._term_to_positions),
            "domain_min_scores": get_domain_min_scores(),
            "domains": dict(domains),
            "sources": dict(sources),
        }

    def reset(self) -> None:
        self.chunks = []
        self.index = None
        self.kb_version = None
        self.kb_content_hash = None
        self._id_to_pos = {}
        self._term_to_positions = {}
        if self.index_file.exists():
            self.index_file.unlink()
        if self.meta_file.exists():
            self.meta_file.unlink()
        self._cleanup_stale_temps()

    def delete_by_document(self, doc_id: str) -> int:
        if not doc_id or not self.chunks:
            return 0
        keep_indices: list[int] = []
        removed = 0
        for idx, chunk in enumerate(self.chunks):
            meta = chunk.get("metadata") or {}
            if (
                str(chunk.get("document_id") or "") == doc_id
                or str(meta.get("document_id") or "") == doc_id
            ):
                removed += 1
            else:
                keep_indices.append(idx)

        if removed == 0:
            return 0

        if not keep_indices:
            self.reset()
            return removed

        new_chunks = [self.chunks[i] for i in keep_indices]
        if self.index is not None and int(self.index.ntotal) == len(self.chunks):
            dim = int(self.index.d)
            vecs = np.vstack(
                [
                    np.asarray(self.index.reconstruct(i), dtype=np.float32)
                    for i in keep_indices
                ]
            )
            vecs = np.ascontiguousarray(vecs, dtype=np.float32)
            self.faiss.normalize_L2(vecs)
            new_index = self.faiss.IndexFlatIP(dim)
            new_index.add(vecs)
            self.index = new_index

        self.chunks = new_chunks
        self._rebuild_lookups()
        self._save_to_disk()
        return removed


class QdrantVectorStore(VectorStore):
    """Qdrant-backed vector store using configured offline embedding provider."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider | None = None,
        url: str | None = None,
    ) -> None:
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.http import models as qmodels
        except ImportError as exc:
            raise RuntimeError("qdrant-client not installed") from exc

        self.embedder = embedding_provider or get_embedding_provider()
        self.client = QdrantClient(
            url=url or os.environ.get("QDRANT_URL", "http://qdrant:6333")
        )
        self.qmodels = qmodels
        self.collection_name = os.environ.get("QDRANT_COLLECTION", "mediscript_corpus")

    def _ensure_collection(self, dim: int) -> None:
        collections = self.client.get_collections().collections
        if not any(c.name == self.collection_name for c in collections):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=self.qmodels.VectorParams(
                    size=dim,
                    distance=self.qmodels.Distance.COSINE,
                ),
            )

    def ingest(
        self,
        chunks: list[dict[str, Any]],
        *,
        kb_version: str | None = None,
        kb_content_hash: str | None = None,
    ) -> int:
        if not chunks:
            return 0
        texts = [str(c.get("text", "")).strip() for c in chunks if c.get("text")]
        valid_chunks = [c for c in chunks if str(c.get("text", "")).strip()]
        if not valid_chunks:
            return 0

        embeddings = self.embedder.embed_documents(texts)
        self._ensure_collection(int(embeddings.shape[1]))

        points = []
        for idx, chunk in enumerate(valid_chunks):
            raw_id = str(chunk.get("id") or uuid.uuid4())
            meta = dict(chunk.get("metadata", {}))
            if kb_version:
                meta.setdefault("kb_version", kb_version)
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, raw_id))
            points.append(
                self.qmodels.PointStruct(
                    id=point_id,
                    vector=embeddings[idx].tolist(),
                    payload={
                        "id": raw_id,
                        "text": chunk["text"],
                        "metadata": meta,
                    },
                )
            )
        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def retrieve(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
        terms: list[str] | None = None,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        combined_query = " ".join(filter(None, [query.strip(), *(terms or [])]))
        if not combined_query:
            return []
        query_emb = self.embedder.embed_query(combined_query)

        qdrant_filters = None
        if filters:
            must_conditions = [
                self.qmodels.FieldCondition(
                    key=f"metadata.{k}",
                    match=self.qmodels.MatchValue(value=v),
                )
                for k, v in filters.items()
            ]
            if must_conditions:
                qdrant_filters = self.qmodels.Filter(must=must_conditions)

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_emb.tolist(),
            query_filter=qdrant_filters,
            limit=top_k,
        )
        formatted = []
        for hit in results.points:
            payload = hit.payload or {}
            formatted.append(
                {
                    "id": payload.get("id", str(hit.id)),
                    "text": payload.get("text", ""),
                    "metadata": payload.get("metadata", {}),
                    "score": float(hit.score),
                    "match_type": "semantic",
                }
            )
        return formatted

    def stats(self) -> dict[str, Any]:
        info = self.client.get_collection(self.collection_name)
        return {
            "store_type": "qdrant",
            "embed_model": self.embedder.model_name,
            "total_chunks": int(info.points_count or 0),
        }

    def reset(self) -> None:
        self.client.delete_collection(self.collection_name)

    def delete_by_document(self, doc_id: str) -> int:
        if not doc_id:
            return 0
        doc_filter = self.qmodels.Filter(
            must=[
                self.qmodels.FieldCondition(
                    key="metadata.document_id",
                    match=self.qmodels.MatchValue(value=doc_id),
                )
            ]
        )
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=self.qmodels.FilterSelector(filter=doc_filter),
        )
        return 1


def get_vector_store() -> VectorStore:
    """Instantiate the configured persistent vector store."""
    store_type = os.environ.get("VECTOR_STORE", "faiss").lower()
    embedder = get_embedding_provider()
    if store_type == "qdrant":
        return QdrantVectorStore(embedding_provider=embedder)
    return FaissVectorStore(embedding_provider=embedder)
