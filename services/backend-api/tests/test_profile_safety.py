"""Tests for Medical Profile validation, brand/allergy/age/pregnancy safety checks, and safety re-check."""

from __future__ import annotations

from io import BytesIO

import httpx
import pytest
from app import main
from app.safety import classifier
from app.safety.classifier import (
    UserProfile,
    derive_age_band,
    guide_tier,
    process_safety,
    resolve_brand_to_generic,
)
from httpx import ASGITransport, AsyncClient
from PIL import Image


def _make_png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 64), color=(255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def test_derive_age_band_and_brand_resolution():
    assert derive_age_band("12") == "pediatric"
    assert derive_age_band("45") == "adult"
    assert derive_age_band("70") == "geriatric"
    assert derive_age_band("") is None
    assert derive_age_band("-2") is None

    assert resolve_brand_to_generic("Ecosprin") == "Aspirin"
    assert resolve_brand_to_generic("Tab Crocin 500mg") == "Paracetamol"
    assert (
        resolve_brand_to_generic("Augmentin") == "Amoxicillin and Clavulanate Potassium"
    )


@pytest.mark.asyncio
async def test_guide_tier_allergy_class_member_and_brand_cross_reactivity(monkeypatch):
    async def _no_rag(*_args, **_kwargs):
        return []

    monkeypatch.setattr(classifier, "get_rag_context", _no_rag)

    async with httpx.AsyncClient(timeout=2.0) as client:
        # Specific drug allergy ("Amoxicillin") triggers cross-reactivity with Ceftriaxone
        alerts_cross = await guide_tier(
            client,
            "Ceftriaxone",
            UserProfile(allergies=["Amoxicillin"]),
            ["Ceftriaxone"],
        )
        assert any(
            a["type"] == "allergy" and a["severity"] == "high" for a in alerts_cross
        )

        # Singular class allergy ("Penicillin") flags brand "Augmentin" (Amoxicillin + Clavulanate)
        alerts_brand = await guide_tier(
            client,
            "Augmentin",
            UserProfile(allergies=["Penicillin"]),
            ["Augmentin"],
        )
        assert any(
            a["type"] == "allergy" and a["severity"] == "high" for a in alerts_brand
        )


@pytest.mark.asyncio
async def test_guide_tier_brand_current_med_interaction_and_dedup(monkeypatch):
    async def _no_rag(*_args, **_kwargs):
        return []

    monkeypatch.setattr(classifier, "get_rag_context", _no_rag)

    async with httpx.AsyncClient(timeout=2.0) as client:
        # "Ecosprin" in current_medications resolves to Aspirin -> Warfarin+Aspirin bleeding alert
        alerts = await guide_tier(
            client,
            "Warfarin",
            UserProfile(current_medications=["Ecosprin"]),
            ["Warfarin"],
        )
        assert len(alerts) == 1
        assert alerts[0]["type"] == "drug_drug"
        assert alerts[0]["severity"] == "high"

        # "Crocin" + "Alcohol" resolves to Paracetamol/Acetaminophen but deduplicates to 1 alert
        crocin_alerts = await guide_tier(
            client,
            "Crocin",
            UserProfile(current_medications=["Alcohol"]),
            ["Crocin"],
        )
        assert len(crocin_alerts) == 1
        assert crocin_alerts[0]["type"] == "drug_drug"


@pytest.mark.asyncio
async def test_guide_tier_pregnancy_lactation_age_and_negation_guard(monkeypatch):
    async def _mock_rag(_client, _gn, section=None):
        if section == "warnings":
            return [
                {
                    "text": (
                        "Do not use during pregnancy because it can cause fetal harm. "
                        "Breast-feeding is not recommended while taking this drug. "
                        "Keep out of reach of children. "
                        "Children and teenagers who have viral illness should avoid due to Reye's syndrome. "
                        "Elderly patients aged 65 years and older have increased risk of gastrointestinal bleeding."
                    ),
                    "metadata": {"source_url": "https://open.fda.gov/test"},
                }
            ]
        if section == "contraindications":
            return [
                {
                    "text": (
                        "Contraindicated in patients with severe renal impairment. "
                        "Not contraindicated in asthma."
                    ),
                    "metadata": {"source_url": "https://open.fda.gov/contra"},
                }
            ]
        if section == "drug_interactions":
            return [
                {
                    "text": "No clinically significant interaction with metformin was observed.",
                    "metadata": {"source_url": "https://open.fda.gov/di"},
                }
            ]
        return []

    monkeypatch.setattr(classifier, "get_rag_context", _mock_rag)

    async with httpx.AsyncClient(timeout=2.0) as client:
        # Pediatric + Pregnancy + Lactation + CKD (synonym -> renal impairment) + Asthma (negated) + Metformin (negated)
        profile = UserProfile(
            age_band="pediatric",
            pregnancy_flag=True,
            lactation_flag=True,
            chronic_conditions=["CKD", "Asthma"],
            current_medications=["Metformin"],
        )
        alerts = await guide_tier(client, "Aspirin", profile, ["Aspirin"])
        types = {a["type"] for a in alerts}
        assert {"pregnancy", "lactation", "age_risk", "drug_condition"}.issubset(types)
        # Asthma & Metformin were negated in the label chunks -> no false positives
        assert not any("asthma" in a["message"].lower() for a in alerts)
        assert not any(
            a["type"] == "drug_drug" and "metformin" in str(a["medications"]).lower()
            for a in alerts
        )

        # Benign "Keep out of reach of children." alone does NOT trigger pediatric warning
        async def _benign_only(_client, _gn, section=None):
            if section == "warnings":
                return [
                    {
                        "text": "Keep out of reach of children. Store at room temperature.",
                        "metadata": {"source_url": "https://open.fda.gov/benign"},
                    }
                ]
            return []

        monkeypatch.setattr(classifier, "get_rag_context", _benign_only)
        benign_alerts = await guide_tier(
            client,
            "Paracetamol",
            UserProfile(age_band="pediatric"),
            ["Paracetamol"],
        )
        assert benign_alerts == []


@pytest.mark.asyncio
async def test_guide_tier_geriatric_age_alert(monkeypatch):
    async def _geriatric_rag(_client, _gn, section=None):
        if section == "warnings":
            return [
                {
                    "text": "Older adults aged 65 years and older have an increased risk of stomach bleeding.",
                    "metadata": {"source_url": "https://open.fda.gov/ger"},
                }
            ]
        return []

    monkeypatch.setattr(classifier, "get_rag_context", _geriatric_rag)

    async with httpx.AsyncClient(timeout=2.0) as client:
        alerts = await guide_tier(
            client,
            "Ibuprofen",
            UserProfile(age_band="geriatric"),
            ["Ibuprofen"],
        )
        assert len(alerts) == 1
        assert alerts[0]["type"] == "age_risk"
        assert "65+" in alerts[0]["message"]


@pytest.mark.asyncio
async def test_profile_validation_recheck_and_extract_alerts(monkeypatch):
    async def _no_rag(*_args, **_kwargs):
        return []

    monkeypatch.setattr(classifier, "get_rag_context", _no_rag)

    app = main.create_app()
    main.limiter.reset()

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="https://backend"
    ) as client:
        reg = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "profile_test@example.com",
                "password": "StrongPassword123!",
            },
        )
        assert reg.status_code == 201
        user_id = reg.json()["user"]["id"]

        # Invalid age and weight rejected with 422
        bad_age = await client.put("/api/v1/profile", json={"age": "-5"})
        assert bad_age.status_code == 422

        bad_weight = await client.put("/api/v1/profile", json={"weight": "900"})
        assert bad_weight.status_code == 422

        # Valid profile normalizes, deduplicates, persists current_medications + lactation_flag, returns updated_at
        save_resp = await client.put(
            "/api/v1/profile",
            json={
                "name": "  Asha Rao ",
                "age": "68",
                "weight": "62.5",
                "allergies": ["Penicillin", "penicillin", "  "],
                "chronic_conditions": ["Hypertension"],
                "current_medications": ["Ecosprin"],
                "pregnancy_flag": False,
                "lactation_flag": True,
            },
        )
        assert save_resp.status_code == 200
        saved_profile = save_resp.json()["profile"]
        assert saved_profile["name"] == "Asha Rao"
        assert saved_profile["allergies"] == ["Penicillin"]
        assert saved_profile["current_medications"] == ["Ecosprin"]
        assert saved_profile["lactation_flag"] is True
        assert saved_profile["updated_at"] is not None

        # Create a stored prescription containing Warfarin (no alert before profile update, or recheck after update)
        db = main.get_db()
        meds = await process_safety(
            httpx.AsyncClient(timeout=2.0),
            [
                {
                    "medicine_name": "Warfarin",
                    "generic_name": "Warfarin",
                    "dosage": "5mg",
                    "frequency": "OD",
                    "confidence": 0.95,
                }
            ],
            UserProfile(),
        )
        doc = db.create_document(
            user_id=user_id,
            document_type="prescription",
            extraction_method="easyocr",
            page_count=1,
            extracted_text="Tab Warfarin 5mg OD",
            explanation="Rx",
            medications=meds,
            safety_alerts=[],
        )

        # Recheck document against saved Medical Profile (which has Ecosprin -> Aspirin!)
        recheck = await client.post(f"/api/v1/documents/{doc['id']}/recheck-safety")
        assert recheck.status_code == 200
        recheck_data = recheck.json()
        assert recheck_data["status"] == "rechecked"
        assert any(
            a["type"] == "drug_drug" and "bleeding" in a["message"].lower()
            for a in recheck_data["safety_alerts"]
        )

        # Verify /api/v1/extract persists & returns safety_alerts
        monkeypatch.setenv("USE_LOCAL_LLM", "true")
        monkeypatch.setattr(main, "is_ollama_available", lambda: _async_val(True))
        monkeypatch.setattr(
            main,
            "extract_document_details",
            lambda **_kw: main.ExtractedDocument(
                text="Tab Warfarin 5mg OD",
                page_count=1,
                extraction_method="easyocr",
                confidence=0.95,
            ),
        )
        monkeypatch.setattr(
            main,
            "extract_medical_data_local",
            lambda _txt: _async_val(
                {
                    "medications": [
                        {
                            "medicine_name": "Warfarin",
                            "dosage": "5mg",
                            "frequency": "OD",
                            "confidence": 0.95,
                        }
                    ],
                    "diagnoses": [],
                }
            ),
        )
        monkeypatch.setattr(main, "retrieve_chunks", lambda **_kw: _async_val([]))

        ext_resp = await client.post(
            "/api/v1/extract",
            files={"file": ("rx.png", _make_png_bytes(), "image/png")},
        )
        assert ext_resp.status_code == 200
        ext_body = ext_resp.json()
        assert len(ext_body["safety_alerts"]) >= 1
        assert any(
            "bleeding" in a["message"].lower() for a in ext_body["safety_alerts"]
        )


async def _async_val(val):
    return val
