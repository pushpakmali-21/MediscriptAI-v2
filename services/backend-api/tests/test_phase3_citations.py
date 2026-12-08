"""Phase 3 tests: Structured citation metadata & citation integrity verification."""

from __future__ import annotations

import pytest
from app import main
from app.citation_guard import enforce_citation_integrity, verify_citation_integrity
from app.rag_bridge import format_rag_results
from httpx import ASGITransport, AsyncClient

from schemas.rag import RetrievedContextChunk


def test_format_rag_results_carries_structured_provenance_metadata():
    raw_hits = [
        {
            "id": "nci:45164",
            "text": "Biopsy is the removal of cells or tissue for examination.",
            "score": 0.96,
            "kb_version": "20261208T150226Z-39d96048222f",
            "metadata": {
                "term": "Biopsy",
                "domain": "oncology_pathology",
                "source_id": "nci_cancer_terms",
                "publisher": "National Cancer Institute (NIH)",
                "source_title": "NCI Dictionary of Cancer Terms",
                "source_url": "https://www.cancer.gov/publications/dictionaries/cancer-terms/def/biopsy",
                "source_version": "NCI Dictionary API v1",
                "retrieved_at": "2025-12-07T14:41:00Z",
                "kb_version": "20261208T150226Z-39d96048222f",
            },
        }
    ]
    prompt_ctx, citations, glossary = format_rag_results(
        raw_hits, report_text="Needle biopsy of prostate performed."
    )
    assert "[nci:45164]" in prompt_ctx
    assert len(citations) == 1
    c = citations[0]
    assert c.chunk_id == "nci:45164"
    assert c.publisher == "National Cancer Institute (NIH)"
    assert c.source_title == "NCI Dictionary of Cancer Terms"
    assert str(c.source_url).startswith("https://www.cancer.gov/")
    assert c.source_version == "NCI Dictionary API v1"
    assert c.retrieved_at == "2025-12-07T14:41:00Z"
    assert c.kb_version == "20261208T150226Z-39d96048222f"

    assert len(glossary) == 1
    assert glossary[0].chunk_id == "nci:45164"
    assert glossary[0].source_version == "NCI Dictionary API v1"
    assert glossary[0].retrieved_at == "2025-12-07T14:41:00Z"


def test_citation_integrity_reject_regenerate_and_downgrade():
    retrieved = [
        RetrievedContextChunk(
            chunk_id="nci:45164",
            source_title="NCI Dictionary",
            publisher="NIH",
            source_url="https://www.cancer.gov/biopsy",
            source_version="v1",
            retrieved_at="2025-12-07T14:41:00Z",
            content="Biopsy removes cells for examination.",
            relevance_score=0.96,
        )
    ]

    bad_check = verify_citation_integrity(
        "This refers to a biopsy [nci:45164] and fabricated stage [nci:999999].",
        retrieved,
    )
    assert not bad_check.is_valid
    assert bad_check.unretrieved_ids == ["nci:999999"]

    # Case 1: regeneration succeeds using only retrieved chunk ID
    final_ok, downgraded_ok, _ = enforce_citation_integrity(
        "Unverified cite [nci:999999].",
        retrieved,
        regenerate_fn=lambda allowed: f"Verified biopsy definition [{allowed[0]}].",
    )
    assert not downgraded_ok
    assert "[nci:45164]" in final_ok
    assert "999999" not in final_ok

    # Case 2: regeneration ALSO hallucinates -> downgraded to retrieved-only summary
    final_down, downgraded, removed = enforce_citation_integrity(
        "Bad cite [nci:999999].",
        retrieved,
        regenerate_fn=lambda _allowed: "Still fabricated [openfda:fake-drug].",
    )
    assert downgraded is True
    assert removed == ["nci:999999"]
    assert "Unverified citations were removed" in final_down
    assert "nci:45164" in final_down
    assert "fake-drug" not in final_down


@pytest.mark.asyncio
async def test_explain_and_chat_enforce_citation_integrity(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'cit_test.db'}")
    monkeypatch.setenv("JWT_SECRET", "test-jwt-secret-key-at-least-32-bytes!!")
    monkeypatch.setenv("ENV", "development")

    retrieved_raw = [
        {
            "id": "nci:45164",
            "text": "Biopsy removes cells or tissues for pathology examination.",
            "score": 0.96,
            "kb_version": "20261208T150226Z-39d96048222f",
            "metadata": {
                "term": "Biopsy",
                "domain": "oncology_pathology",
                "source_id": "nci_cancer_terms",
                "publisher": "National Cancer Institute (NIH)",
                "source_title": "NCI Dictionary of Cancer Terms",
                "source_url": "https://www.cancer.gov/biopsy",
                "source_version": "v1",
                "retrieved_at": "2025-12-07T14:41:00Z",
                "kb_version": "20261208T150226Z-39d96048222f",
            },
        }
    ]

    async def _fake_retrieve(*_args, **_kwargs):
        return retrieved_raw

    explain_calls: list[list[str] | None] = []

    async def _fake_explain(
        report_text,
        rag_context="",
        document_type="general_clinical",
        model=None,
        strict_allowed_ids=None,
    ):
        explain_calls.append(strict_allowed_ids)
        if strict_allowed_ids is None:
            # First pass cites nonexistent chunk ID
            text = "### 1. Plain-English Summary\nSee [nci:404040]."
        else:
            # Regenerated pass obeys retrieved allowlist
            text = "### 1. Plain-English Summary\nA biopsy [nci:45164] checks cells."
        return {
            "model": "gemma:7b",
            "explanation": text,
            "disclaimer": "Educational only.",
        }

    chat_calls: list[list[str] | None] = []

    async def _fake_chat(
        question,
        report_text,
        rag_context="",
        safety_tier="explanation",
        history=None,
        model=None,
        strict_allowed_ids=None,
    ):
        chat_calls.append(strict_allowed_ids)
        # Keep hallucinating even on retry -> triggers downgrade
        return "Unverified claim [medlineplus:nonexistent-topic]."

    monkeypatch.setattr(main, "retrieve_chunks", _fake_retrieve)
    monkeypatch.setattr(main, "explain_medical_report", _fake_explain)
    monkeypatch.setattr(main, "answer_report_question", _fake_chat)

    app = main.create_app()
    main.limiter.reset()
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="https://backend"
    ) as client:
        reg = await client.post(
            "/api/v1/auth/register",
            json={"email": "cit_user@example.com", "password": "StrongPassword123!"},
        )
        assert reg.status_code == 201

        explain_resp = await client.post(
            "/api/v1/explain-report",
            data={"report_text": "Biopsy specimen of benign tissue lesion."},
        )
        assert explain_resp.status_code == 200
        exp_data = explain_resp.json()
        assert len(explain_calls) == 2
        assert explain_calls[1] == ["nci:45164"]
        assert exp_data["citation_integrity_downgraded"] is False
        assert exp_data["kb_version"] == "20261208T150226Z-39d96048222f"
        assert "[nci:45164]" in exp_data["explanation"]
        assert exp_data["retrieved_sources"][0]["source_version"] == "v1"
        assert (
            exp_data["retrieved_sources"][0]["retrieved_at"] == "2025-12-07T14:41:00Z"
        )

        chat_resp = await client.post(
            "/api/v1/chat",
            json={
                "question": "What does biopsy mean in my report?",
                "report_text": "Biopsy specimen benign.",
                "document_id": exp_data["document_id"],
            },
        )
        assert chat_resp.status_code == 200
        chat_data = chat_resp.json()
        assert len(chat_calls) == 2
        assert chat_data["citation_integrity_downgraded"] is True
        assert "Unverified citations were removed" in chat_data["answer"]
        assert "nonexistent-topic" not in chat_data["answer"]
        assert [s["chunk_id"] for s in chat_data["retrieved_sources"]] == ["nci:45164"]
