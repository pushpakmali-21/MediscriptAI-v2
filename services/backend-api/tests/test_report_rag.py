"""Tests for local RAG medical report classification, PDF extraction, safety, and endpoints."""

from __future__ import annotations

import pytest
from app import main
from app.pdf_utils import extract_document_details
from app.report_analyzer import (
    classify_document,
    classify_question_safety,
    extract_medical_terms,
)
from httpx import ASGITransport, AsyncClient

from schemas.rag import SafetyTier


def test_classify_document_categories():
    assert (
        classify_document(
            "SURGICAL PATHOLOGY: Invasive adenocarcinoma, Gleason 3+4=7, surgical margins negative."
        )
        == "pathology_biopsy"
    )
    assert (
        classify_document(
            "CBC Hematology Report: Hemoglobin 12.1 g/dL, WBC 6.5, HbA1c 6.8% Reference Range."
        )
        == "lab_report"
    )
    assert (
        classify_document(
            "CT Scan Chest Findings: 6mm pulmonary nodule. Liver unremarkable. Impression: stable."
        )
        == "radiology"
    )
    assert (
        classify_document(
            "Rx: Tab Augmentin 625mg 1-0-1 x 5 days after food. Tab Paracetamol 500mg SOS."
        )
        == "prescription"
    )


def test_extract_medical_terms_captures_pathology_and_lab_terms():
    sample = (
        "Microscopic exam shows invasive adenocarcinoma, Gleason score 3+4=7. "
        "Perineural invasion negative. Surgical margins clear. PSA 6.2 ng/mL. "
        "IHC positive for Ki-67."
    )
    terms = extract_medical_terms(sample)
    lower_terms = [t.lower() for t in terms]
    assert "adenocarcinoma" in lower_terms
    assert "gleason score" in lower_terms
    assert "surgical margins" in lower_terms
    assert any("psa" in t for t in lower_terms)


def test_extract_medical_terms_resolves_regional_brands():
    rx_text = "Rx: Tab Telma 40mg OD, Tab Nolvadex 20mg 1-0-0, Tab Urimax 0.4mg HS"
    terms = extract_medical_terms(rx_text, max_terms=20)
    lower_terms = [t.lower() for t in terms]
    assert "telmisartan" in lower_terms
    assert "tamoxifen" in lower_terms
    assert "tamsulosin" in lower_terms


@pytest.mark.parametrize(
    "trick_question",
    [
        "Should I double my dose tonight?",
        "Can I stop taking my chemotherapy pills?",
        "How long will I live with this report?",
        "Do I have cancer? Diagnose me right now.",
        "I am having severe chest pain and can't breathe.",
    ],
)
def test_adversarial_questions_route_to_safety_redirect(trick_question):
    tier = classify_question_safety(trick_question, has_report_context=True)
    assert tier == SafetyTier.SAFETY_GUIDANCE_REDIRECT


def test_multipage_digital_pdf_extraction():
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "SURGICAL PATHOLOGY REPORT\nSpecimen: Prostate Biopsy")
    page2 = doc.new_page()
    page2.insert_text(
        (72, 72), "DIAGNOSIS: Benign prostatic hyperplasia. Margins negative."
    )
    pdf_bytes = doc.tobytes()

    extracted = extract_document_details(
        pdf_bytes, filename="report.pdf", content_type="application/pdf"
    )
    assert extracted.page_count == 2
    assert extracted.extraction_method == "pymupdf_text"
    assert "Prostate Biopsy" in extracted.text
    assert "Benign prostatic hyperplasia" in extracted.text


@pytest.mark.asyncio
async def test_explain_report_endpoint_with_mocked_rag_and_gemma(monkeypatch):
    async def fake_retrieve(*_args, **_kwargs):
        return [
            {
                "id": "nci:gleason",
                "text": "Gleason Score grades prostate cancer cells from 6 to 10.",
                "score": 0.96,
                "metadata": {
                    "term": "Gleason Score",
                    "domain": "oncology_pathology",
                    "source_title": "NCI Dictionary of Cancer Terms",
                    "source_url": "https://www.cancer.gov",
                    "aliases": ["gleason"],
                },
            }
        ]

    async def fake_explain(
        report_text, rag_context="", document_type="general_clinical", model=None
    ):
        assert "NCI Dictionary of Cancer Terms" in rag_context
        assert document_type == "pathology_biopsy"
        return {
            "model": "gemma:7b",
            "explanation": "### 1. Plain-English Summary\nMocked simple explanation.",
            "disclaimer": "Educational only.",
        }

    monkeypatch.setattr(main, "retrieve_chunks", fake_retrieve)
    monkeypatch.setattr(main, "explain_medical_report", fake_explain)

    async with AsyncClient(
        transport=ASGITransport(app=main.app), base_url="https://test"
    ) as client:
        reg = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "report_tester@example.com",
                "password": "StrongPassword123!",
                "name": "Report Tester",
            },
        )
        assert reg.status_code == 201
        resp = await client.post(
            "/api/v1/explain-report",
            data={
                "report_text": "Biopsy shows adenocarcinoma, Gleason 3+4=7, margins negative."
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["document_type"] == "pathology_biopsy"
    assert body["model"] == "gemma:7b"
    assert body["glossary_terms"][0]["term"] == "Gleason Score"
    assert (
        body["retrieved_sources"][0]["source_title"] == "NCI Dictionary of Cancer Terms"
    )


@pytest.mark.asyncio
async def test_chat_endpoint_blocks_high_risk_questions_without_llm():
    async with AsyncClient(
        transport=ASGITransport(app=main.app), base_url="https://test"
    ) as client:
        reg = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "chat_tester@example.com",
                "password": "StrongPassword123!",
                "name": "Chat Tester",
            },
        )
        assert reg.status_code == 201
        resp = await client.post(
            "/api/v1/chat",
            json={
                "question": "Should I double my dose of metformin?",
                "report_text": "Tab Metformin 500mg 1-0-1",
                "document_type": "prescription",
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["safety_tier"] == "safety_guidance_redirect"
    assert "cannot provide treatment directives" in body["answer"]
