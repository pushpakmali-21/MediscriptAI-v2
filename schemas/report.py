"""Schemas for local RAG medical report explanation and follow-up Q&A."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from schemas.rag import RetrievedContextChunk, SafetyTier


class DocumentCategory(str, Enum):
    PATHOLOGY_BIOPSY = "pathology_biopsy"
    LAB_REPORT = "lab_report"
    RADIOLOGY = "radiology"
    PRESCRIPTION = "prescription"
    GENERAL_CLINICAL = "general_clinical"


class GlossaryTermExplanation(BaseModel):
    term: str
    domain: str = "general_medical"
    plain_explanation: str
    context_in_report: str | None = None
    source_title: str = "Local Medical Knowledge Base"
    source_url: str | None = None
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)


class ReportExplainResponse(BaseModel):
    status: str = "success"
    document_id: str | None = None
    source: str = "local_ollama_rag"
    model: str
    document_type: DocumentCategory = DocumentCategory.GENERAL_CLINICAL
    extraction_method: str
    page_count: int = 1
    text_preview: str
    extracted_text: str
    explanation: str
    glossary_terms: list[GlossaryTermExplanation] = Field(default_factory=list)
    retrieved_sources: list[RetrievedContextChunk] = Field(default_factory=list)
    medications: list[dict[str, Any]] = Field(default_factory=list)
    diagnoses: list[str] = Field(default_factory=list)
    safety_alerts: list[dict[str, Any]] = Field(default_factory=list)
    disclaimer: str


class ReportChatMessage(BaseModel):
    role: str
    content: str


class ReportChatRequest(BaseModel):
    question: str = Field(..., min_length=2)
    report_text: str = ""
    document_type: str = "general_clinical"
    document_id: str | None = None
    history: list[ReportChatMessage] = Field(default_factory=list)


class ReportChatResponse(BaseModel):
    status: str = "success"
    model: str
    safety_tier: SafetyTier
    answer: str
    retrieved_sources: list[RetrievedContextChunk] = Field(default_factory=list)
    medical_disclaimer: str
