"""
MediScript-AI Central Backend & Orchestration API.
Coordinates local Vision/VLM, Entity Extraction, Medical RAG, and Safety Guardrails.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from schemas.rag import SafetyTier
from schemas.report import (
    DocumentCategory,
    ReportChatRequest,
    ReportChatResponse,
    ReportExplainResponse,
)

from .ollama_client import (
    MEDICAL_DISCLAIMER,
    OLLAMA_MODEL,
    OLLAMA_VLM_MODEL,
    answer_report_question,
    explain_medical_report,
    extract_medical_data_local,
    get_ollama_status,
    is_ollama_available,
)
from .pdf_utils import ExtractedDocument, extract_document_details
from .rag_bridge import format_rag_results, retrieve_chunks
from .report_analyzer import (
    build_safety_redirect_message,
    classify_document,
    classify_question_safety,
    extract_medical_terms,
)

load_dotenv(Path(__file__).resolve().parents[3] / ".env")
logger = logging.getLogger(__name__)

try:
    from google import genai  # type: ignore
    from google.genai import types  # type: ignore
except ImportError:
    genai = None
    types = None

app = FastAPI(
    title="MediScript-AI Orchestration API",
    version="0.2.0",
    description="Local-first backend orchestrating document OCR/VLM, medical RAG retrieval, and plain-English explanation.",
)

_raw_origins = os.environ.get(
    "ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
)
_allowed_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

VISION_SERVICE_URL = os.environ.get("VISION_SERVICE_URL", "http://vision:8001")
EXTRACTION_SERVICE_URL = os.environ.get(
    "EXTRACTION_SERVICE_URL", "http://extraction:8002"
)
RAG_SERVICE_URL = os.environ.get("RAG_SERVICE_URL", "http://rag:8003")


@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check() -> dict[str, Any]:
    ollama_info = await get_ollama_status()
    return {
        "service": "backend",
        "status": "healthy",
        "version": "0.2.0",
        "local_llm_default": os.environ.get("USE_LOCAL_LLM", "true").lower() == "true",
        "ollama": {
            "available": ollama_info["available"],
            "model": OLLAMA_MODEL,
            "vlm_model": OLLAMA_VLM_MODEL,
            "installed_models": ollama_info["models"],
        },
    }


def _parse_gemini_json(response_text: str) -> dict[str, Any]:
    fenced_json = re.search(
        r"```(?:\s*json)?\s*(.*?)\s*```",
        response_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    json_text = fenced_json.group(1) if fenced_json else response_text

    if not fenced_json:
        json_match = re.search(r"\{.*\}", response_text, flags=re.DOTALL)
        if json_match:
            json_text = json_match.group(0)

    data = json.loads(json_text.strip())
    if not isinstance(data, dict):
        raise TypeError("Model response must be a JSON object")
    return data


async def call_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    retries: int = 2,
    **kwargs: Any,
) -> httpx.Response:
    for attempt in range(retries + 1):
        try:
            resp = await client.request(method, url, **kwargs)
            resp.raise_for_status()
            return resp
        except httpx.HTTPError:
            if attempt == retries:
                raise
            await asyncio.sleep(2**attempt)
    raise RuntimeError("Unreachable")


async def _gather_rag_for_text(
    text: str,
    terms: list[str],
    top_k: int = 8,
) -> tuple[str, list[Any], list[Any]]:
    """Query local RAG using extracted medical terms + document snippets across pages."""
    raw_results: list[dict[str, Any]] = []

    # 1. Primary multi-term + opening summary query
    lead_query = " ".join(terms[:8]) if terms else text[:400]
    primary_hits = await retrieve_chunks(
        query=lead_query,
        terms=terms,
        top_k=top_k,
        min_score=0.35,
    )
    raw_results.extend(primary_hits)

    # 2. If document is multi-page/long, query middle/tail section terms too
    if len(text) > 2000:
        tail_terms = terms[8:16]
        tail_query = " ".join(tail_terms) if tail_terms else text[-600:]
        tail_hits = await retrieve_chunks(
            query=tail_query,
            terms=tail_terms,
            top_k=4,
            min_score=0.35,
        )
        raw_results.extend(tail_hits)

    return format_rag_results(raw_results, report_text=text)


def _parse_user_profile(profile_raw: str | None) -> Any:
    from .safety.classifier import UserProfile

    if not profile_raw:
        return UserProfile()
    try:
        return UserProfile(**json.loads(profile_raw))
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        logger.warning("Failed to parse user profile: %s", exc)
        return UserProfile()


@app.post("/api/v1/explain-report", response_model=ReportExplainResponse)
async def explain_report_endpoint(
    file: UploadFile | None = None,
    report_text: str | None = Form(None),
    doc_type: str | None = Form(None),
    profile: str | None = Form(None),
    use_vlm: bool = Form(True),
) -> ReportExplainResponse:
    """
    Accepts any uploaded medical report (biopsy, oncology, lab, radiology, or
    prescription PDF/image/text) or pasted text, extracts content locally, retrieves
    verified medical definitions from the local RAG store, and produces a plain-English
    explanation via Ollama Gemma 7B.
    """
    doc_info: ExtractedDocument | None = None
    if file is not None:
        file_bytes = await file.read()
        doc_info = extract_document_details(
            file_bytes=file_bytes,
            filename=file.filename or "",
            content_type=file.content_type or "",
            prefer_vlm=use_vlm,
        )

    extracted_text = doc_info.text if doc_info else ""
    if not extracted_text and report_text:
        extracted_text = report_text.strip()
        doc_info = ExtractedDocument(
            text=extracted_text,
            page_count=1,
            extraction_method="pasted_text",
            confidence=1.0,
        )

    if not extracted_text or doc_info is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No readable text found. Upload a valid PDF/image/text file or paste report text.",
        )

    detected_category = classify_document(extracted_text, user_hint=doc_type)
    terms = extract_medical_terms(extracted_text)

    # Retrieve grounded medical definitions from local RAG
    rag_context, retrieved_sources, glossary_terms = await _gather_rag_for_text(
        extracted_text, terms=terms, top_k=10
    )

    # Extract structured medications/diagnoses if it's a prescription or mentions medications
    medications: list[dict[str, Any]] = []
    diagnoses: list[str] = []
    safety_alerts: list[dict[str, Any]] = []

    if detected_category == DocumentCategory.PRESCRIPTION.value:
        try:
            structured = await extract_medical_data_local(extracted_text)
            raw_meds = structured.get("medications") or []
            diagnoses = [str(d) for d in (structured.get("diagnoses") or [])]

            from .safety.classifier import process_safety

            user_profile = _parse_user_profile(profile)
            formatted_meds = [
                {
                    "medicine_name": m.get("medicine_name", "Unknown"),
                    "generic_name": m.get("medicine_name"),
                    "dosage": m.get("dosage", ""),
                    "frequency": m.get("frequency", ""),
                    "duration": m.get("duration", ""),
                    "instructions": m.get("instructions", ""),
                    "confidence": float(m.get("confidence", 0.8) or 0.8),
                    "rag_context": "",
                }
                for m in raw_meds
                if isinstance(m, dict)
            ]
            async with httpx.AsyncClient(timeout=5.0) as client:
                medications = await process_safety(client, formatted_meds, user_profile)

            for med in medications:
                safety_alerts.extend((med.get("safety") or {}).get("alerts", []))
                if not med.get("rag_context") and med.get("medicine_name"):
                    med_hits = await retrieve_chunks(
                        query=str(med["medicine_name"]),
                        terms=[str(med["medicine_name"])],
                        top_k=2,
                        min_score=0.35,
                    )
                    if med_hits:
                        med["rag_context"] = str(med_hits[0].get("text", ""))[:360]
        except (httpx.HTTPError, ValueError, TypeError, json.JSONDecodeError) as exc:
            logger.warning("Optional medication structuring skipped: %s", exc)

    try:
        llm_result = await explain_medical_report(
            report_text=extracted_text,
            rag_context=rag_context,
            document_type=detected_category,
        )
    except (httpx.HTTPError, ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Local Ollama explanation failed: {exc!s}. Ensure Ollama is running with '{OLLAMA_MODEL}'.",
        ) from exc

    preview = extracted_text[:350] + ("..." if len(extracted_text) > 350 else "")
    return ReportExplainResponse(
        status="success",
        source="local_ollama_rag",
        model=llm_result["model"],
        document_type=DocumentCategory(detected_category),
        extraction_method=doc_info.extraction_method,
        page_count=doc_info.page_count,
        text_preview=preview,
        extracted_text=extracted_text,
        explanation=llm_result["explanation"],
        glossary_terms=glossary_terms,
        retrieved_sources=retrieved_sources,
        medications=medications,
        diagnoses=diagnoses,
        safety_alerts=safety_alerts,
        disclaimer=llm_result["disclaimer"],
    )


@app.post("/api/v1/chat", response_model=ReportChatResponse)
async def report_chat_endpoint(req: ReportChatRequest) -> ReportChatResponse:
    """
    Follow-up Q&A grounded in the uploaded medical report and local RAG knowledge base.
    Enforces 3-tier safety routing before calling local Gemma 7B.
    """
    question = req.question.strip()
    safety_tier = classify_question_safety(
        question, has_report_context=bool(req.report_text.strip())
    )

    if safety_tier == SafetyTier.SAFETY_GUIDANCE_REDIRECT:
        return ReportChatResponse(
            status="success",
            model=OLLAMA_MODEL,
            safety_tier=SafetyTier.SAFETY_GUIDANCE_REDIRECT,
            answer=build_safety_redirect_message(question),
            retrieved_sources=[],
            medical_disclaimer=MEDICAL_DISCLAIMER,
        )

    q_terms = extract_medical_terms(question, max_terms=8)
    raw_hits = await retrieve_chunks(
        query=question,
        terms=q_terms,
        top_k=5,
        min_score=0.35,
    )
    rag_context, retrieved_sources, _ = format_rag_results(
        raw_hits, report_text=req.report_text
    )

    try:
        answer = await answer_report_question(
            question=question,
            report_text=req.report_text,
            rag_context=rag_context,
            safety_tier=safety_tier.value,
            history=[m.model_dump() for m in req.history],
        )
    except (httpx.HTTPError, ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Local Ollama chat failed: {exc!s}. Ensure Ollama is running.",
        ) from exc

    return ReportChatResponse(
        status="success",
        model=OLLAMA_MODEL,
        safety_tier=safety_tier,
        answer=answer,
        retrieved_sources=retrieved_sources,
        medical_disclaimer=MEDICAL_DISCLAIMER,
    )


@app.post("/api/v1/extract", status_code=status.HTTP_200_OK)
async def extract_prescription(
    file: UploadFile,
    profile: str | None = Form(None),
    use_vlm: bool = Form(True),
) -> Any:
    """
    Prescription extraction endpoint. Defaults to 100% local pipeline (Ollama
    qwen3.5:4b VLM + EasyOCR + Gemma 7B + local RAG) when USE_LOCAL_LLM is true.
    """
    use_local = os.environ.get("USE_LOCAL_LLM", "true").lower() == "true"
    use_legacy_gemini = os.environ.get("USE_LEGACY_GEMINI", "false").lower() == "true"
    image_bytes = await file.read()

    if use_legacy_gemini and not use_local:
        return await _extract_legacy_gemini(file.content_type, image_bytes)

    if use_local:
        if not await is_ollama_available():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Local Ollama server is not reachable on localhost:11434.",
            )
        doc_info = extract_document_details(
            file_bytes=image_bytes,
            filename=file.filename or "",
            content_type=file.content_type or "",
            prefer_vlm=use_vlm,
        )
        if not doc_info.text:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not extract readable text from the uploaded document.",
            )
        try:
            extracted = await extract_medical_data_local(doc_info.text)
        except (httpx.HTTPError, ValueError, json.JSONDecodeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Local Gemma extraction failed: {exc!s}",
            ) from exc

        from .safety.classifier import process_safety

        user_profile = _parse_user_profile(profile)
        raw_meds = extracted.get("medications") or []
        formatted_meds = []
        for m in raw_meds:
            if not isinstance(m, dict):
                continue
            med_name = str(m.get("medicine_name") or "Unknown")
            formatted_meds.append(
                {
                    "medicine_name": med_name,
                    "generic_name": med_name,
                    "dosage": str(m.get("dosage") or ""),
                    "frequency": str(m.get("frequency") or ""),
                    "duration": str(m.get("duration") or ""),
                    "instructions": str(m.get("instructions") or ""),
                    "confidence": float(m.get("confidence", 0.8) or 0.8),
                    "rag_context": "",
                }
            )

        async with httpx.AsyncClient(timeout=5.0) as client:
            enriched_meds = await process_safety(client, formatted_meds, user_profile)

        for med in enriched_meds:
            if not med.get("rag_context") and med.get("medicine_name"):
                hits = await retrieve_chunks(
                    query=str(med["medicine_name"]),
                    terms=[str(med["medicine_name"])],
                    top_k=1,
                    min_score=0.35,
                )
                if hits:
                    med["rag_context"] = str(hits[0].get("text", ""))[:360]

        return {
            "medications": enriched_meds,
            "diagnoses": [str(d) for d in (extracted.get("diagnoses") or [])],
            "general_notes": str(extracted.get("general_notes") or ""),
            "extracted_text": doc_info.text,
            "status": "success",
            "source": f"local_ollama ({doc_info.extraction_method} + {OLLAMA_MODEL})",
            "pipeline_status": {
                "vision": doc_info.extraction_method,
                "extraction": OLLAMA_MODEL,
                "rag": "local_faiss",
                "safety": "3_tier",
            },
        }

    # Microservice pipeline (when USE_LOCAL_LLM=false and USE_LEGACY_GEMINI=false)
    pipeline_status = {
        "vision": "pending",
        "extraction": "pending",
        "rag": "pending",
        "safety": "pending",
    }

    timeout = httpx.Timeout(20.0, connect=5.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            files = {"file": (file.filename, image_bytes, file.content_type)}
            vision_resp = await call_with_retry(
                client, "POST", f"{VISION_SERVICE_URL}/ocr", files=files, retries=1
            )
            vision_data = vision_resp.json()
            pipeline_status["vision"] = "ok"
        except httpx.HTTPError as exc:
            pipeline_status["vision"] = "failed"
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Vision service failed: {exc!s}",
            ) from exc

        try:
            extract_resp = await call_with_retry(
                client,
                "POST",
                f"{EXTRACTION_SERVICE_URL}/extract",
                json=vision_data,
                retries=1,
            )
            extraction_data = extract_resp.json()
            pipeline_status["extraction"] = "ok"
        except httpx.HTTPError as exc:
            pipeline_status["extraction"] = "failed"
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Extraction service failed: {exc!s}",
            ) from exc

        from .safety.classifier import process_safety

        user_profile = _parse_user_profile(profile)
        medications = extraction_data.get("medications", [])
        formatted_meds = [
            {
                "medicine_name": m.get("name_normalized") or m.get("name_raw"),
                "generic_name": m.get("generic_name"),
                "dosage": (m.get("dosage") or {}).get("raw", ""),
                "dosage_parsed": m.get("dosage"),
                "frequency": (m.get("dosage") or {}).get("raw", ""),
                "duration": str((m.get("dosage") or {}).get("duration_days", "")),
                "instructions": "",
                "confidence": m.get("confidence", 0.0),
                "needs_review": m.get("needs_review", False),
                "rag_context": "",
            }
            for m in medications
        ]
        try:
            enriched_meds = await process_safety(client, formatted_meds, user_profile)
            pipeline_status["rag"] = "ok"
            pipeline_status["safety"] = "ok"
        except (httpx.RequestError, ValueError, TypeError) as exc:
            logger.warning("RAG/Safety failure: %s", exc)
            enriched_meds = formatted_meds
            pipeline_status["rag"] = "degraded"
            pipeline_status["safety"] = "degraded"

        return {
            "medications": enriched_meds,
            "diagnoses": extraction_data.get("diagnoses", []),
            "general_notes": extraction_data.get("general_notes", ""),
            "pipeline_status": pipeline_status,
            "status": "success",
            "source": "pipeline",
        }


async def _extract_legacy_gemini(content_type: str | None, image_bytes: bytes) -> Any:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GEMINI_API_KEY is not configured.",
        )
    if genai is None or types is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Gemini SDK is unavailable.",
        )

    try:
        client = genai.Client(api_key=api_key)
        model_name = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")
        prompt = (
            "You are a medical data extraction AI. Read this prescription or clinical notes image. "
            "Extract the following information into a JSON object:\n"
            "1. 'medications': array with keys `medicine_name`, `dosage`, `frequency`, `duration`, `instructions`, `confidence`.\n"
            "2. 'diagnoses': array of strings.\n"
            "3. 'general_notes': string summary.\n"
            'Return ONLY valid JSON: { "medications": [], "diagnoses": [], "general_notes": "" }.'
        )
        image_part = types.Part.from_bytes(
            data=image_bytes,
            mime_type=content_type or "image/jpeg",
        )
        response = await client.aio.models.generate_content(
            model=model_name,
            contents=[image_part, prompt],
        )
        if not response.text:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Empty response returned from Gemini.",
            )
        data = _parse_gemini_json(response.text.strip())
        data["status"] = "success"
        data["source"] = "gemini"
        return data
    except (httpx.RequestError, ValueError, TypeError, RuntimeError) as exc:
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content={
                "error": f"Gemini API request failed: {exc!s}",
                "status": "failed",
            },
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
