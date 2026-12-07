"""Unit tests for the persistent hybrid FAISS RAG store."""

from __future__ import annotations

import numpy as np

from services.rag.app.embeddings import EmbeddingProvider
from services.rag.app.vector_store import FaissVectorStore


class _FakeEmbedder(EmbeddingProvider):
    """Deterministic offline embedding stub so tests run without Ollama."""

    model_name = "fake-embed-8d"

    @staticmethod
    def _vec(text: str) -> np.ndarray:
        lower = text.lower()
        features = [
            1.0 if "gleason" in lower or "prostate" in lower else 0.0,
            1.0 if "margin" in lower else 0.0,
            1.0 if "adenocarcinoma" in lower or "cancer" in lower else 0.0,
            1.0 if "paracetamol" in lower or "acetaminophen" in lower else 0.0,
            1.0 if "hba1c" in lower or "sugar" in lower else 0.0,
            1.0 if "radiology" in lower or "lesion" in lower else 0.0,
            0.2,
            0.1,
        ]
        return np.asarray(features, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


def test_faiss_persistence_and_deduplication(tmp_path):
    store_dir = tmp_path / "vector_store"
    chunks = [
        {
            "id": "nci:gleason",
            "text": "Gleason Score grades prostate cancer cells from 6 to 10.",
            "metadata": {
                "term": "Gleason Score",
                "aliases": ["gleason", "grade group"],
                "domain": "oncology_pathology",
                "source": "nci_cancer_terms",
            },
        },
        {
            "id": "openfda:paracetamol",
            "text": "Paracetamol (Acetaminophen) relieves pain and fever.",
            "metadata": {
                "term": "Paracetamol",
                "aliases": ["Dolo", "Crocin", "Acetaminophen"],
                "domain": "medication",
                "source": "openfda",
            },
        },
    ]

    store = FaissVectorStore(
        embedding_provider=_FakeEmbedder(), store_path=str(store_dir)
    )
    assert store.ingest(chunks) == 2
    # Duplicate IDs should be skipped
    assert store.ingest(chunks) == 0

    # Reload from disk into a fresh instance
    reloaded = FaissVectorStore(
        embedding_provider=_FakeEmbedder(), store_path=str(store_dir)
    )
    stats = reloaded.stats()
    assert stats["total_chunks"] == 2
    assert stats["domains"]["oncology_pathology"] == 1

    # Exact alias match should resolve 'Dolo' to Paracetamol
    hits = reloaded.retrieve("What is Dolo?", terms=["Dolo"], top_k=2)
    assert hits
    assert hits[0]["id"] == "openfda:paracetamol"
    assert hits[0]["score"] >= 0.9


def test_faiss_reset_clears_disk(tmp_path):
    store_dir = tmp_path / "vector_store"
    store = FaissVectorStore(
        embedding_provider=_FakeEmbedder(), store_path=str(store_dir)
    )
    store.ingest(
        [
            {
                "id": "t1",
                "text": "HbA1c blood sugar average.",
                "metadata": {"term": "HbA1c"},
            }
        ]
    )
    assert (store_dir / "index.faiss").exists()

    store.reset()
    assert not (store_dir / "index.faiss").exists()
    assert store.stats()["total_chunks"] == 0
