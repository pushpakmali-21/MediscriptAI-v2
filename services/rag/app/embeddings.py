"""Offline embedding providers for MediScript AI RAG service."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any

import httpx
import numpy as np


class EmbeddingProvider(ABC):
    """Abstract interface for generating text embeddings locally."""

    model_name: str

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return a 2D float32 numpy array of shape (len(texts), dim)."""

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """Return a 1D float32 numpy array of shape (dim,)."""


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Generates embeddings locally via Ollama's /api/embed (or /api/embeddings) endpoint."""

    def __init__(
        self,
        model_name: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.model_name = model_name or os.environ.get(
            "OLLAMA_EMBED_MODEL", "nomic-embed-text"
        )
        self.base_url = (
            base_url or os.environ.get("OLLAMA_URL", "http://localhost:11434")
        ).rstrip("/")
        self.timeout_seconds = timeout_seconds

    def _embed_batch_sync(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        with httpx.Client(timeout=self.timeout_seconds) as client:
            # Prefer modern /api/embed endpoint (supports batched input)
            resp = client.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model_name, "input": texts},
            )
            if resp.status_code == 404:
                # Fallback for older Ollama servers supporting single-input /api/embeddings
                vectors: list[list[float]] = []
                for text in texts:
                    single_resp = client.post(
                        f"{self.base_url}/api/embeddings",
                        json={"model": self.model_name, "prompt": text},
                    )
                    single_resp.raise_for_status()
                    data = single_resp.json()
                    vec = data.get("embedding")
                    if not isinstance(vec, list):
                        raise TypeError(
                            f"Invalid Ollama /api/embeddings payload: {data!r}"
                        )
                    vectors.append(vec)
                return vectors

            resp.raise_for_status()
            payload: dict[str, Any] = resp.json()
            embeddings = payload.get("embeddings")
            if not isinstance(embeddings, list) or len(embeddings) != len(texts):
                raise RuntimeError(
                    f"Unexpected Ollama /api/embed response shape for model '{self.model_name}'"
                )
            return embeddings

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        batch_size = int(os.environ.get("EMBED_BATCH_SIZE", "32"))
        all_vectors: list[list[float]] = []
        for idx in range(0, len(texts), batch_size):
            batch = texts[idx : idx + batch_size]
            all_vectors.extend(self._embed_batch_sync(batch))

        return np.asarray(all_vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        vectors = self._embed_batch_sync([text])
        return np.asarray(vectors[0], dtype=np.float32)


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Fallback local SentenceTransformer provider (uses HF cache when offline)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
        self._model = SentenceTransformer(model_name, local_files_only=local_only)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        arr = self._model.encode(texts, convert_to_numpy=True)
        return np.asarray(arr, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        arr = self._model.encode([text], convert_to_numpy=True)
        return np.asarray(arr[0], dtype=np.float32)


def get_embedding_provider() -> EmbeddingProvider:
    """Create the configured local embedding provider."""
    provider_type = os.environ.get("EMBEDDING_PROVIDER", "ollama").lower()
    if provider_type in {"sentence_transformer", "sentence-transformers", "hf"}:
        model = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        return SentenceTransformerEmbeddingProvider(model_name=model)
    model = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    return OllamaEmbeddingProvider(model_name=model)
