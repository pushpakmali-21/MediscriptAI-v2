"""Phase 3 tests: SOURCES.yaml governance, staged ingestion, idempotency, atomic swaps, admin audit log, and eval metrics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from httpx import ASGITransport, AsyncClient

from eval.run_rag_eval import (
    EvalCase,
    evaluate_rag_store,
    write_eval_artifacts,
)
from scripts.ingest_medical_kb import (
    chunk_records,
    deduplicate_records,
    fetch_and_load_sources,
    normalize_record,
    prepare_pipeline_chunks,
    run_ingestion,
    validate_record,
)
from services.rag.app import main as rag_main
from services.rag.app.embeddings import EmbeddingProvider
from services.rag.app.vector_store import FaissVectorStore


class _FakeEmbedder(EmbeddingProvider):
    model_name = "phase3-fake-8d"

    @staticmethod
    def _vec(text: str) -> np.ndarray:
        lower = text.lower()
        features = [
            1.0 if "gleason" in lower or "prostate" in lower else 0.0,
            1.0 if "biopsy" in lower or "tissue" in lower else 0.0,
            1.0 if "paracetamol" in lower or "fever" in lower else 0.0,
            1.0 if "hba1c" in lower or "glucose" in lower else 0.0,
            1.0 if "nodule" in lower or "lung" in lower else 0.0,
            1.0 if "once daily" in lower or "od" in lower else 0.0,
            0.05,
            0.05,
        ]
        return np.asarray(features, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


# ── 3.1 Source Registry & Licence Governance ───────────────────────────────


def test_real_sources_yaml_and_changelog_are_valid():
    repo_root = Path(__file__).resolve().parents[3]
    corpus_dir = repo_root / "data" / "corpus"
    sources_file = corpus_dir / "SOURCES.yaml"
    changelog = corpus_dir / "CHANGELOG.md"

    assert sources_file.is_file()
    assert changelog.is_file()
    assert "Baseline Snapshot" in changelog.read_text(encoding="utf-8")

    approved, skipped = fetch_and_load_sources(
        sources_file, corpus_dir, verify_sha256=True
    )
    approved_ids = {s["id"] for s in approved}
    skipped_ids = {s.source_id: s.reason for s in skipped}

    assert approved_ids == {
        "nci_cancer_terms",
        "medlineplus",
        "openfda",
        "core_medical_glossary",
        "regional_brand_mapping",
    }
    assert "cims_india_monographs" in skipped_ids
    assert "ddinter_academic_dataset" in skipped_ids


def test_pipeline_skips_unclear_licence_and_sha_mismatch(tmp_path: Path):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()

    ok_file = corpus_dir / "approved.json"
    ok_payload = json.dumps(
        [
            {
                "id": "src:1",
                "term": "Biopsy",
                "domain": "oncology_pathology",
                "plain_summary": "Removal of cells or tissues for microscope exam.",
            }
        ]
    )
    ok_file.write_text(ok_payload, encoding="utf-8")
    ok_sha = hashlib.sha256(ok_payload.encode("utf-8")).hexdigest()

    bad_sha_file = corpus_dir / "tampered.json"
    bad_sha_file.write_text("[]", encoding="utf-8")

    unregistered = corpus_dir / "stray_unlicensed.json"
    unregistered.write_text("[]", encoding="utf-8")

    unclear_file = corpus_dir / "unclear.json"
    unclear_file.write_text(
        json.dumps(
            [
                {
                    "id": "bad:1",
                    "term": "SecretDrug",
                    "domain": "medication",
                    "plain_summary": "Proprietary content that cannot be redistributed.",
                }
            ]
        ),
        encoding="utf-8",
    )

    sources_yaml = corpus_dir / "SOURCES.yaml"
    sources_yaml.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "sources": [
                    {
                        "id": "approved_src",
                        "file": "approved.json",
                        "publisher": "NIH",
                        "title": "Approved Ref",
                        "url": "https://example.org/ref",
                        "retrieved_at": "2026-12-08T00:00:00Z",
                        "version_or_edition": "v1.0",
                        "licence": "CC0-1.0 Public Domain",
                        "allow_local_redistribution": True,
                        "terms_url": "https://example.org/terms",
                        "sha256": ok_sha,
                        "reviewed_by": "qa",
                        "status": "approved",
                    },
                    {
                        "id": "unclear_src",
                        "file": "unclear.json",
                        "publisher": "Unknown",
                        "title": "Unclear Source",
                        "url": "https://example.org/unclear",
                        "retrieved_at": "2026-12-08T00:00:00Z",
                        "version_or_edition": "v1",
                        "licence": "Unclear non-commercial terms",
                        "allow_local_redistribution": False,
                        "terms_url": "https://example.org/t",
                        "sha256": "deadbeef",
                        "reviewed_by": "qa",
                        "status": "skipped",
                        "skip_reason": "Unclear licence",
                    },
                    {
                        "id": "tampered_src",
                        "file": "tampered.json",
                        "publisher": "NIH",
                        "title": "Tampered File",
                        "url": "https://example.org/t2",
                        "retrieved_at": "2026-12-08T00:00:00Z",
                        "version_or_edition": "v1",
                        "licence": "CC0-1.0",
                        "allow_local_redistribution": True,
                        "terms_url": "https://example.org/t",
                        "sha256": "0" * 64,
                        "reviewed_by": "qa",
                        "status": "approved",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    chunks, stats = prepare_pipeline_chunks(
        sources_file=sources_yaml, corpus_dir=corpus_dir
    )
    assert stats.approved_sources == ["approved_src"]
    skipped_map = {s.source_id: s.reason for s in stats.skipped_sources}
    assert "unclear_src" in skipped_map
    assert "tampered_src" in skipped_map
    assert "stray_unlicensed.json" in skipped_map
    assert len(chunks) == 1
    assert chunks[0]["metadata"]["publisher"] == "NIH"
    assert chunks[0]["metadata"]["source_version"] == "v1.0"


# ── 3.2 Staged Validation, Dedup, Dry-Run, Idempotency & Atomic Swap ───────


def test_validation_normalization_dedup_and_chunk_metadata():
    # Reject empty plain_summary, short text, missing term, non-ASCII mojibake
    assert not validate_record(
        {"term": "", "domain": "lab_test", "plain_summary": "Valid summary long enough"}
    )[0]
    assert not validate_record(
        {"term": "HbA1c", "domain": "", "plain_summary": "Valid summary long enough"}
    )[0]
    assert not validate_record(
        {"term": "HbA1c", "domain": "lab_test", "plain_summary": ""}
    )[0]
    assert not validate_record(
        {"term": "HbA1c", "domain": "lab_test", "plain_summary": "Too short"}
    )[0]
    assert not validate_record(
        {"term": "HbA1c", "domain": "lab_test", "plain_summary": "§¶©®¥£±÷¿¡§¶©®¥£±÷¿¡"}
    )[0]

    n1 = normalize_record(
        {
            "id": "core:od",
            "source_id": "core_medical_glossary",
            "publisher": "MediScript",
            "source_title": "Core Shorthand",
            "source_url": "https://example.org/shorthand",
            "source_version": "v1",
            "retrieved_at": "2026-12-08T00:00:00Z",
            "term": "  OD  ",
            "domain": "prescription_shorthand",
            "aliases": [],
            "plain_summary": "OD means take once daily as prescribed by your clinician.",
        }
    )
    assert n1["domain"] == "shorthand"
    assert "once daily" in [a.lower() for a in n1["aliases"]]

    # Exact duplicate within source merges aliases; near-duplicate text hash dropped
    dup_exact = dict(n1, aliases=["o.d."])
    near_dup = dict(
        n1,
        id="core:od2",
        term="Once Daily Alias",
        plain_summary="OD means take once daily as prescribed by your clinician!",
    )
    deduped, exact_dups, near_dups = deduplicate_records([n1, dup_exact, near_dup])
    assert len(deduped) == 1
    assert exact_dups == 1
    assert near_dups == 1
    assert "o.d." in [a.lower() for a in deduped[0]["aliases"]]

    chunks, kb_ver, kb_hash = chunk_records(deduped)
    assert kb_ver.endswith(f"-{kb_hash[:12]}")
    meta = chunks[0]["metadata"]
    for key in (
        "domain",
        "term",
        "aliases",
        "source_id",
        "source_url",
        "source_version",
        "chunk_id",
        "retrieved_at",
        "kb_version",
    ):
        assert meta[key]


def test_ingestion_dry_run_idempotency_resume_and_atomic_swap(
    tmp_path: Path, monkeypatch
):
    corpus_dir = tmp_path / "corpus"
    store_dir = tmp_path / "store"
    corpus_dir.mkdir()

    records = [
        {
            "id": "c1",
            "term": "Gleason Score",
            "domain": "oncology_pathology",
            "plain_summary": "Gleason score grades prostate cancer tissue patterns on biopsy.",
        },
        {
            "id": "c2",
            "term": "Paracetamol",
            "domain": "medication",
            "plain_summary": "Paracetamol reduces fever and relieves mild to moderate pain.",
        },
    ]
    data_text = json.dumps(records)
    (corpus_dir / "sample.json").write_text(data_text, encoding="utf-8")
    sha = hashlib.sha256(data_text.encode("utf-8")).hexdigest()
    sources_yaml = corpus_dir / "SOURCES.yaml"
    sources_yaml.write_text(
        yaml.safe_dump(
            {
                "sources": [
                    {
                        "id": "sample_src",
                        "file": "sample.json",
                        "publisher": "PubMed Test",
                        "title": "Sample Ref",
                        "url": "https://example.org/sample",
                        "retrieved_at": "2026-12-08T00:00:00Z",
                        "version_or_edition": "2026.1",
                        "licence": "CC0-1.0",
                        "allow_local_redistribution": True,
                        "terms_url": "https://example.org/terms",
                        "sha256": sha,
                        "reviewed_by": "qa",
                        "status": "approved",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "services.rag.app.vector_store.get_embedding_provider",
        lambda: _FakeEmbedder(),
    )

    # Dry-run writes nothing to store_dir
    dry_stats = run_ingestion(
        corpus_dir=corpus_dir,
        sources_file=sources_yaml,
        store_dir=store_dir,
        direct=True,
        dry_run=True,
    )
    assert dry_stats.chunk_count == 2
    assert len(dry_stats.added_ids) == 2
    assert not (store_dir / "index.faiss").exists()

    # First real run ingests 2 chunks
    run_ingestion(
        corpus_dir=corpus_dir,
        sources_file=sources_yaml,
        store_dir=store_dir,
        direct=True,
        kb_version="20261208T000000Z-test1234",
        resume=True,
        batch_size=1,
    )
    assert (store_dir / "index.faiss").is_file()
    assert not (store_dir / ".ingest_checkpoint.json").exists()

    # Re-ingestion is strictly idempotent
    stats_again = run_ingestion(
        corpus_dir=corpus_dir,
        sources_file=sources_yaml,
        store_dir=store_dir,
        direct=True,
    )
    assert len(stats_again.unchanged_ids) == 2
    assert len(stats_again.added_ids) == 0

    reloaded = FaissVectorStore(
        embedding_provider=_FakeEmbedder(), store_path=str(store_dir)
    )
    assert reloaded.stats()["total_chunks"] == 2
    assert reloaded.stats()["kb_version"] == "20261208T000000Z-test1234"

    # Atomic swap guarantees crash during write leaves live index/chunks intact
    before_meta = (store_dir / "chunks.json").read_text(encoding="utf-8")

    def _broken_write_index(*_args, **_kwargs):
        raise OSError("Simulated disk failure during FAISS write")

    monkeypatch.setattr(reloaded.faiss, "write_index", _broken_write_index)
    with pytest.raises(OSError, match="Simulated disk failure"):
        reloaded.ingest(
            [
                {
                    "id": "c3",
                    "text": "Biopsy removes cells for exam.",
                    "metadata": {"term": "Biopsy"},
                }
            ]
        )
    assert (store_dir / "chunks.json").read_text(encoding="utf-8") == before_meta
    assert not list(store_dir.glob("*.tmp"))


# ── 3.3 Admin-only Endpoints + Audit Log ───────────────────────────────────


@pytest.mark.asyncio
async def test_admin_endpoints_reject_internal_token_and_write_audit_log(
    tmp_path: Path, monkeypatch
):
    store_dir = tmp_path / "rag_audit_store"
    fake_store = FaissVectorStore(
        embedding_provider=_FakeEmbedder(), store_path=str(store_dir)
    )
    monkeypatch.setattr(rag_main, "vector_store", fake_store)
    monkeypatch.setenv("RAG_STORE_PATH", str(store_dir))
    monkeypatch.setenv("INTERNAL_API_TOKEN", "internal-secret-token-32-bytes-min!!")
    monkeypatch.setenv("ADMIN_API_TOKEN", "admin-secret-token-32-bytes-minimum!")
    monkeypatch.setenv("ENV", "development")
    monkeypatch.setenv("ALLOW_RESET", "true")

    async with AsyncClient(
        transport=ASGITransport(app=rag_main.app), base_url="http://rag"
    ) as client:
        # Unauthenticated /stats -> 401 and logged
        r1 = await client.get("/stats")
        assert r1.status_code == 401

        # INTERNAL_API_TOKEN is rejected on /stats, /ingest, and /reset -> 401 and logged
        internal_hdr = {"Authorization": "Bearer internal-secret-token-32-bytes-min!!"}
        assert (await client.get("/stats", headers=internal_hdr)).status_code == 401
        assert (
            await client.post("/ingest", headers=internal_hdr, json={"chunks": []})
        ).status_code == 401
        assert (await client.post("/reset", headers=internal_hdr)).status_code == 401

        # ADMIN_API_TOKEN succeeds on /ingest -> /stats -> /reset
        admin_hdr = {"Authorization": "Bearer admin-secret-token-32-bytes-minimum!"}
        ing = await client.post(
            "/ingest",
            headers=admin_hdr,
            json={
                "kb_version": "20261208T010101Z-abc123",
                "kb_content_hash": "abc123",
                "chunks": [
                    {
                        "id": "nci:45164",
                        "text": "Biopsy removes cells or tissue for examination.",
                        "metadata": {
                            "term": "Biopsy",
                            "domain": "oncology_pathology",
                            "publisher": "NCI",
                            "source_version": "v1",
                            "retrieved_at": "2026-12-08T00:00:00Z",
                            "source_url": "https://www.cancer.gov/biopsy",
                        },
                    }
                ],
            },
        )
        assert ing.status_code == 200
        assert ing.json()["kb_version"] == "20261208T010101Z-abc123"

        st = await client.get("/stats", headers=admin_hdr)
        assert st.status_code == 200
        assert st.json()["total_chunks"] == 1

        rst = await client.post("/reset", headers=admin_hdr)
        assert rst.status_code == 200

        # Audit log read endpoint is admin-only too
        assert (await client.get("/audit-log", headers=internal_hdr)).status_code == 401
        audit_resp = await client.get("/audit-log", headers=admin_hdr)
        assert audit_resp.status_code == 200
        entries = audit_resp.json()["entries"]

    assert len(entries) == 7
    rejected = [e for e in entries if e["outcome"] == "rejected"]
    allowed = [e for e in entries if e["outcome"] == "allowed"]
    assert len(rejected) == 4
    assert len(allowed) == 3

    ingest_entry = next(e for e in allowed if e["action"] == "POST /ingest")
    assert ingest_entry["kb_version_before"] is None
    assert ingest_entry["kb_version_after"] == "20261208T010101Z-abc123"
    assert ingest_entry["counts"]["ingested"] == 1
    assert ingest_entry["who"].startswith("admin:")
    assert "admin-secret-token" not in json.dumps(entries)


# ── 3.5 Per-Domain Thresholds & Eval Metrics ───────────────────────────────


def test_per_domain_eval_metrics_calibration_and_todo_output(tmp_path: Path):
    store = FaissVectorStore(
        embedding_provider=_FakeEmbedder(), store_path=str(tmp_path / "eval_store")
    )
    store.ingest(
        [
            {
                "id": "nci:gleason",
                "text": "Gleason Score grades prostate cancer.",
                "metadata": {"term": "Gleason Score", "domain": "oncology_pathology"},
            }
        ],
        kb_version="20261208T000000Z-eval",
    )
    cases = [
        EvalCase(
            domain="oncology_pathology",
            query="Gleason Score 3+4",
            terms=["Gleason Score"],
            expected_keywords=["gleason", "prostate"],
        ),
        EvalCase(
            domain="lab_test",
            query="NT-proBNP biomarker level",
            terms=["NT-proBNP"],
            expected_keywords=["natriuretic", "bnp"],
        ),
    ]
    report = evaluate_rag_store(store, cases=cases, tune_thresholds=True)
    assert report["domains"]["oncology_pathology"]["recall_at_k"] == 1.0
    assert report["domains"]["lab_test"]["not_found_rate"] == 1.0
    assert len(report["low_recall_terms"]) == 1
    assert report["low_recall_terms"][0]["terms"] == ["NT-proBNP"]

    j_path, todo_path = write_eval_artifacts(
        report,
        report_json_path=tmp_path / "report.json",
        expansion_todo_path=tmp_path / "TODO.md",
    )
    assert j_path.is_file()
    assert "NT-proBNP" in todo_path.read_text(encoding="utf-8")
