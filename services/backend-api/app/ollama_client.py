"""Async local Ollama client for Gemma 7B report explanation, extraction, and grounded Q&A."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma:7b")
OLLAMA_VLM_MODEL = os.environ.get("OLLAMA_VLM_MODEL", "qwen3.5:4b")
OLLAMA_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")

MEDICAL_DISCLAIMER = (
    "This explanation is generated locally by an AI assistant for educational purposes only. "
    "It does not constitute a clinical diagnosis or medical advice. "
    "Always consult your doctor or oncologist to discuss your clinical findings and care plan."
)

_DOC_TYPE_GUIDANCE = {
    "pathology_biopsy": (
        "Focus on what tissue/specimen was sampled, whether cancer or abnormal cells "
        "were found, what grading/staging terms (e.g., Gleason, Grade Group, TNM, "
        "differentiation) mean, margin status, and biomarker/IHC markers."
    ),
    "lab_report": (
        "Focus on what each blood/urine test panel measures, clearly explain values "
        "that appear flagged or outside typical ranges without diagnosing, and translate "
        "lab acronyms into everyday English."
    ),
    "radiology": (
        "Focus on which organ or body region was scanned, what 'unremarkable' or normal "
        "structures mean, and what terms like nodule, lesion, cyst, or effusion describe."
    ),
    "prescription": (
        "Focus on explaining what each prescribed medicine is commonly used for, decoding "
        "frequency/timing abbreviations (1-0-1, OD, BD, TDS, SOS, AC/PC), and highlighting "
        "any practical safety precautions from the verified drug reference."
    ),
    "general_clinical": (
        "Break down the main clinical findings, diagnoses, lab values, and medical "
        "abbreviations into calm, clear everyday English."
    ),
}


async def get_ollama_status() -> dict[str, Any]:
    """Check if the local Ollama server is reachable and list available models."""
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{OLLAMA_URL}/api/tags")
            if resp.status_code != 200:
                return {"available": False, "models": []}
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            return {"available": True, "models": models}
    except (httpx.HTTPError, ValueError):
        return {"available": False, "models": []}


async def is_ollama_available() -> bool:
    """Check if the local Ollama server is running and reachable."""
    status_info = await get_ollama_status()
    return bool(status_info["available"])


def _clean_json_response(raw_text: str) -> dict[str, Any]:
    """Extract and parse JSON from model output, handling potential markdown fencing."""
    cleaned = raw_text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if match:
        cleaned = match.group(1).strip()
    else:
        obj_match = re.search(r"\{[\s\S]*\}", cleaned)
        if obj_match:
            cleaned = obj_match.group(0).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise TypeError("Model response must be a JSON object")
    return parsed


def _chunk_report_text(
    text: str, max_chars: int = 8500, overlap: int = 400
) -> list[str]:
    """Split oversized multi-page reports on paragraph boundaries to fit 8K context."""
    stripped = text.strip()
    if len(stripped) <= max_chars:
        return [stripped]

    chunks: list[str] = []
    start = 0
    while start < len(stripped):
        end = min(len(stripped), start + max_chars)
        if end < len(stripped):
            split_pos = stripped.rfind("\n", start + max_chars // 2, end)
            if split_pos > start:
                end = split_pos
        piece = stripped[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(stripped):
            break
        start = max(end - overlap, start + 1)
    return chunks


async def _call_ollama_chat(
    messages: list[dict[str, Any]],
    model: str | None = None,
    temperature: float = 0.2,
    num_ctx: int = 8192,
) -> str:
    selected_model = model or OLLAMA_MODEL
    timeout = httpx.Timeout(120.0, connect=5.0)
    payload: dict[str, Any] = {
        "model": selected_model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_ctx": num_ctx,
        },
    }
    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
        response.raise_for_status()
        data = response.json()
        return (data.get("message") or {}).get("content", "").strip()


async def explain_medical_report(
    report_text: str,
    rag_context: str = "",
    document_type: str = "general_clinical",
    model: str | None = None,
) -> dict[str, Any]:
    """
    Generate a patient-friendly, RAG-grounded breakdown of a medical/pathology
    report or prescription using the local Ollama Gemma model.
    """
    selected_model = model or OLLAMA_MODEL
    domain_hint = _DOC_TYPE_GUIDANCE.get(
        document_type, _DOC_TYPE_GUIDANCE["general_clinical"]
    )

    system_prompt = (
        "You are an empathetic, accurate medical communication assistant. "
        "Translate complex medical reports, biopsy/pathology findings, lab results, "
        "imaging reports, and prescriptions into plain, calm 8th-grade English for patients.\n\n"
        f"Document focus: {domain_hint}\n\n"
        "Strict Grounding & Safety Rules:\n"
        "- Base your definitions on the provided Verified Reference Sources whenever available, and cite the source title in parentheses (e.g., 'NCI Dictionary of Cancer Terms').\n"
        "- Do NOT invent test results, staging, or prognosis statistics not written in the document.\n"
        "- Do NOT diagnose or recommend starting, stopping, or changing any treatment or dosage.\n"
        "- Clearly distinguish between abnormal/positive findings and normal/negative findings.\n\n"
        "Return clean Markdown with these exact 4 sections:\n"
        "### 1. Plain-English Summary\n"
        "### 2. Key Findings Explained\n"
        "### 3. Technical Terms & Definitions\n"
        "### 4. Questions to Ask Your Doctor"
    )

    chunks = _chunk_report_text(report_text)
    if len(chunks) == 1:
        user_prompt = (
            f"Medical Document ({document_type.replace('_', ' ')}):\n"
            f"---\n{chunks[0]}\n---"
        )
        if rag_context:
            user_prompt += (
                "\n\nVerified Reference Sources (use these for definitions and cite them):\n"
                f"{rag_context}\n"
            )
        explanation = await _call_ollama_chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model=selected_model,
        )
    else:
        # Multi-page synthesis for reports exceeding 8K context
        section_notes: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            note = await _call_ollama_chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "Summarize the clinical findings, values, and technical terms "
                            "in this section of a medical report in plain English. Keep all "
                            "numbers, specimen names, and negative/positive findings accurate."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Part {idx} of {len(chunks)}:\n{chunk}",
                    },
                ],
                model=selected_model,
            )
            section_notes.append(f"Part {idx}:\n{note}")

        merged_prompt = (
            "Combine these section summaries of a multi-page medical document into one "
            "clear, cohesive patient explanation.\n\n" + "\n\n".join(section_notes)
        )
        if rag_context:
            merged_prompt += (
                "\n\nVerified Reference Sources (use these for definitions and cite them):\n"
                f"{rag_context}\n"
            )
        explanation = await _call_ollama_chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": merged_prompt},
            ],
            model=selected_model,
        )

    return {
        "model": selected_model,
        "explanation": explanation,
        "disclaimer": MEDICAL_DISCLAIMER,
    }


async def answer_report_question(
    question: str,
    report_text: str,
    rag_context: str = "",
    safety_tier: str = "explanation",
    history: list[dict[str, str]] | None = None,
    model: str | None = None,
) -> str:
    """Answer a follow-up patient question grounded in the report and verified RAG sources."""
    selected_model = model or OLLAMA_MODEL
    trimmed_report = report_text[:7000] + (
        "\n...[truncated for length]" if len(report_text) > 7000 else ""
    )

    system_prompt = (
        "You are MediScript AI, a calm, empathetic medical document assistant. "
        "Answer the user's question in simple, plain English using ONLY:\n"
        "1. What is explicitly stated in the uploaded medical document.\n"
        "2. The Verified Reference Sources provided below.\n\n"
        f"Safety Mode: {safety_tier}.\n"
        "Rules:\n"
        "- Cite the source title in parentheses when explaining a medical term or drug.\n"
        "- If the answer is not in the document or verified sources, state that clearly and advise asking their doctor.\n"
        "- Never diagnose, predict survival/prognosis, or instruct the patient to change or stop medications."
    )

    context_block = ""
    if trimmed_report:
        context_block += f"Uploaded Medical Document:\n---\n{trimmed_report}\n---\n\n"
    if rag_context:
        context_block += f"Verified Reference Sources:\n{rag_context}\n\n"

    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for msg in (history or [])[-4:]:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content[:1000]})

    messages.append(
        {
            "role": "user",
            "content": f"{context_block}Patient Question: {question}",
        }
    )

    return await _call_ollama_chat(messages, model=selected_model, temperature=0.2)


async def extract_medical_data_local(
    raw_text: str,
    model: str | None = None,
) -> dict[str, Any]:
    """
    Locally extract structured clinical data (medications, diagnoses, notes)
    from unstructured report or prescription text using Gemma.
    """
    selected_model = model or OLLAMA_MODEL

    prompt = (
        "You are a medical data extraction AI. Read this clinical notes or prescription text.\n"
        "Extract the following information into a single JSON object:\n"
        "1. 'medications': an array of objects with keys: `medicine_name`, `dosage`, `frequency`, `duration`, `instructions`, and `confidence` (0.0 to 1.0).\n"
        "2. 'diagnoses': an array of strings representing conditions, symptoms, or findings mentioned.\n"
        "3. 'general_notes': a string summary of any other clinical findings or exam details.\n\n"
        'Return ONLY valid JSON matching this format: {"medications": [], "diagnoses": [], "general_notes": ""}. '
        "Do not include explanation or markdown code fences outside the JSON."
    )

    content = await _call_ollama_chat(
        [
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"Text to extract from:\n\n{raw_text[:8000]}"},
        ],
        model=selected_model,
        temperature=0.1,
    )
    return _clean_json_response(content)
