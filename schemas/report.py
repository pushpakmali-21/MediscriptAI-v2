"""Schemas for local RAG medical report explanation and follow-up Q&A."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

from schemas.rag import RetrievedContextChunk, SafetyTier

PROMPT_VERSION = "2026-12-08.phase4.v1"


class DocumentCategory(str, Enum):
    PATHOLOGY_BIOPSY = "pathology_biopsy"
    LAB_REPORT = "lab_report"
    RADIOLOGY = "radiology"
    PRESCRIPTION = "prescription"
    GENERAL_CLINICAL = "general_clinical"


class GlossaryTermExplanation(BaseModel):
    chunk_id: str | None = None
    term: str
    domain: str = "general_medical"
    plain_explanation: str
    context_in_report: str | None = None
    source_title: str = "Local Medical Knowledge Base"
    publisher: str | None = None
    source_url: str | None = None
    source_version: str | None = None
    retrieved_at: str | None = None
    kb_version: str | None = None
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)


class SourceSpan(BaseModel):
    """Exact character offset and page reference tying an extracted value/claim to source text."""

    page: int = Field(default=1, ge=1)
    start_char: int | None = Field(default=None, ge=0)
    end_char: int | None = Field(default=None, ge=0)
    snippet: str = ""
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    extraction_source: str | None = None
    vlm_derived: bool = False


class ReportStatement(BaseModel):
    """A factual statement grounded strictly in the uploaded document text."""

    statement: str = Field(..., min_length=1)
    source_label: Literal["from_report", "from_verified_sources", "not_available"] = (
        "from_report"
    )
    source_span: SourceSpan | None = None
    chunk_id: str | None = None


class CitedContextStatement(BaseModel):
    """A general medical explanation statement grounded strictly in a verified RAG chunk."""

    statement: str = Field(..., min_length=1)
    source_label: Literal["from_verified_sources"] = "from_verified_sources"
    chunk_id: str = Field(..., min_length=1)
    source_title: str | None = None
    source_url: str | None = None


class ExtractedValueTrace(BaseModel):
    """Structured extracted medication, dosage, date, or lab reading with exact span traceability."""

    field_type: Literal["medication", "strength", "frequency", "date", "lab_value"]
    name: str
    value: str
    unit: str | None = None
    raw_text: str
    source_span: SourceSpan
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    extraction_source: str = "plain_text"
    vlm_derived: bool = False
    needs_verification: bool = False
    verification_prompt: str | None = None


class StructuredReportContract(BaseModel):
    """Validated JSON contract required from LLM report explanation generation (Phase 4.1)."""

    report_says: list[ReportStatement] = Field(default_factory=list)
    general_context: list[CitedContextStatement] = Field(default_factory=list)
    not_found_in_sources: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    questions_for_doctor: list[str] = Field(default_factory=list)
    disclaimer: str = ""
    kb_version: str | None = None
    model: str = ""
    prompt_version: str = PROMPT_VERSION


class ReportExplainResponse(BaseModel):
    status: str = "success"
    document_id: str | None = None
    kb_version: str | None = None
    prompt_version: str = PROMPT_VERSION
    source: str = "local_ollama_rag"
    model: str
    document_type: DocumentCategory = DocumentCategory.GENERAL_CLINICAL
    extraction_method: str
    page_count: int = 1
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    vlm_used: bool = False
    text_preview: str
    extracted_text: str
    explanation: str
    report_says: list[ReportStatement] = Field(default_factory=list)
    general_context: list[CitedContextStatement] = Field(default_factory=list)
    not_found_in_sources: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    questions_for_doctor: list[str] = Field(default_factory=list)
    extracted_traces: list[ExtractedValueTrace] = Field(default_factory=list)
    numeric_cross_check_warnings: list[str] = Field(default_factory=list)
    injection_detected: bool = False
    output_contract_error: bool = False
    glossary_terms: list[GlossaryTermExplanation] = Field(default_factory=list)
    retrieved_sources: list[RetrievedContextChunk] = Field(default_factory=list)
    medications: list[dict[str, Any]] = Field(default_factory=list)
    diagnoses: list[str] = Field(default_factory=list)
    safety_alerts: list[dict[str, Any]] = Field(default_factory=list)
    citation_integrity_downgraded: bool = False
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
    kb_version: str | None = None
    prompt_version: str = PROMPT_VERSION
    safety_tier: SafetyTier
    routing_category: str | None = None
    answer: str
    retrieved_sources: list[RetrievedContextChunk] = Field(default_factory=list)
    citation_integrity_downgraded: bool = False
    injection_detected: bool = False
    medical_disclaimer: str
