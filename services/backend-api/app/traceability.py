"""Traceability spans, OCR word-confidence aggregation, and deterministic numeric cross-checks."""

from __future__ import annotations

import os
import re
from typing import Any

from schemas.report import ExtractedValueTrace, SourceSpan

# Threshold set from eval/baseline_rev1.md where clean printed EasyOCR stays >= 0.80
# (3.7% CER) while noisy/handwritten prescriptions fall below 0.75 (10.2%-16.3% CER).
OCR_VERIFY_THRESHOLD = float(os.environ.get("OCR_VERIFY_THRESHOLD", "0.75"))

VERIFICATION_PROMPT_TEXT = "Please verify this value against your document"

_PAGE_MARKER_RE = re.compile(r"---\s*Page\s+(\d+)\s*---")
_MED_LINE_RE = re.compile(
    r"\b(Tab(?:let)?|Cap(?:sule)?|Inj(?:ection)?|Syr(?:up)?)\.?[\s]+([A-Za-z][A-Za-z0-9-]{1,35})(?:[\s]+(\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|iu|%)))?(?:[\s]+(OD|BD|BID|TDS|TID|QID|HS|SOS|PRN|[0-2](?:-[0-2]){2,3}))?",
    re.IGNORECASE,
)
_DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4})\b",
    re.IGNORECASE,
)
_LAB_VAL_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9/+\-\s]{1,28}?)\s*(?::|=|\bis\b)?\s*(\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?|\d\+\d=\d+)\s*(mg/dL|ng/mL|g/dL|U/L|mEq/L|mmol/L|mmHg|cells/uL|%|mm|cm)?(?=\s|,|;|$|\.)",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.:#-])\d+(?:\.\d+)?(?![A-Za-z0-9_.:#-])")
_INLINE_CHUNK_TAG_RE = re.compile(r"\[[^\]]+\]")
_HEADING_NUM_RE = re.compile(r"^(#{1,6}\s+)\d+(\.\s*)", re.MULTILINE)


def normalize_extraction_source(method: str, vlm_used: bool = False) -> str:
    lower = (method or "").strip().lower()
    if vlm_used or "vlm" in lower:
        return "ollama_vlm"
    if "easyocr" in lower or "ocr" in lower:
        return "easyocr"
    if "pymupdf" in lower:
        return "digital_pdf"
    if "pasted" in lower:
        return "pasted_text"
    return "plain_text"


def resolve_page_for_offset(text: str, start_char: int | None) -> int:
    """Resolve 1-based page number for a character offset using `--- Page N ---` headers."""
    if start_char is None or start_char < 0:
        return 1
    current_page = 1
    for match in _PAGE_MARKER_RE.finditer(text):
        if match.start() <= start_char:
            current_page = int(match.group(1))
        else:
            break
    return current_page


def _snippet_around(text: str, start: int, end: int, pad: int = 36) -> str:
    left = max(0, start - pad)
    right = min(len(text), end + pad)
    return text[left:right].replace("\n", " ").strip()


def compute_phrase_confidence(
    phrase: str,
    ocr_words: list[dict[str, Any]] | None,
    default_conf: float = 1.0,
) -> float:
    """Compute per-field confidence from EasyOCR per-word scores using minimum matched token score."""
    if not ocr_words:
        return float(default_conf)
    tokens = [re.sub(r"[^a-z0-9.]", "", t.lower()) for t in phrase.split()]
    tokens = [t for t in tokens if len(t) >= 2]
    if not tokens:
        return float(default_conf)

    matched: list[float] = []
    for tok in tokens:
        for word_obj in ocr_words:
            w_norm = re.sub(r"[^a-z0-9.]", "", str(word_obj.get("text", "")).lower())
            if w_norm and (tok == w_norm or tok in w_norm or w_norm in tok):
                matched.append(float(word_obj.get("confidence", default_conf)))
    if not matched:
        return float(default_conf)
    return min(matched)


def find_source_span(
    text: str,
    needle: str,
    *,
    ocr_words: list[dict[str, Any]] | None = None,
    extraction_source: str = "plain_text",
    vlm_derived: bool = False,
    default_confidence: float = 1.0,
) -> SourceSpan:
    """Locate `needle` (or a key token from it) in `text` and return exact SourceSpan."""
    cleaned = needle.strip()
    idx = -1
    matched_len = 0
    if cleaned:
        m = re.search(re.escape(cleaned), text, flags=re.IGNORECASE)
        if m:
            idx = m.start()
            matched_len = len(m.group(0))
        else:
            first_tok = next((t for t in cleaned.split() if len(t) >= 3), "")
            if first_tok:
                m2 = re.search(re.escape(first_tok), text, flags=re.IGNORECASE)
                if m2:
                    idx = m2.start()
                    matched_len = len(m2.group(0))

    if idx < 0:
        snippet = text[:120].replace("\n", " ").strip()
        conf = compute_phrase_confidence(cleaned, ocr_words, default_confidence)
        return SourceSpan(
            page=1,
            start_char=None,
            end_char=None,
            snippet=snippet,
            confidence=round(conf, 4),
            extraction_source=extraction_source,
            vlm_derived=vlm_derived,
        )

    end = idx + matched_len
    page = resolve_page_for_offset(text, idx)
    conf = compute_phrase_confidence(cleaned, ocr_words, default_confidence)
    return SourceSpan(
        page=page,
        start_char=idx,
        end_char=end,
        snippet=_snippet_around(text, idx, end),
        confidence=round(conf, 4),
        extraction_source=extraction_source,
        vlm_derived=vlm_derived,
    )


def extract_traceable_entities(
    text: str,
    *,
    ocr_words: list[dict[str, Any]] | None = None,
    extraction_method: str = "plain_text",
    vlm_used: bool = False,
    base_confidence: float = 1.0,
) -> list[ExtractedValueTrace]:
    """Extract medications, strengths, frequencies, dates, and lab values with char/page spans."""
    traces: list[ExtractedValueTrace] = []
    seen_keys: set[tuple[str, int]] = set()
    source_tag = normalize_extraction_source(extraction_method, vlm_used)
    is_vlm = vlm_used or source_tag == "ollama_vlm"

    def _build_trace(
        field_type: Any,
        name: str,
        value: str,
        start: int,
        end: int,
        unit: str | None = None,
    ) -> ExtractedValueTrace:
        raw_slice = text[start:end].strip()
        conf = compute_phrase_confidence(
            f"{name} {value}", ocr_words, default_conf=base_confidence
        )
        needs_verify = conf < OCR_VERIFY_THRESHOLD
        span = SourceSpan(
            page=resolve_page_for_offset(text, start),
            start_char=start,
            end_char=end,
            snippet=_snippet_around(text, start, end),
            confidence=round(conf, 4),
            extraction_source=source_tag,
            vlm_derived=is_vlm,
        )
        return ExtractedValueTrace(
            field_type=field_type,
            name=name,
            value=value,
            unit=unit,
            raw_text=raw_slice,
            source_span=span,
            confidence=round(conf, 4),
            extraction_source=source_tag,
            vlm_derived=is_vlm,
            needs_verification=needs_verify,
            verification_prompt=VERIFICATION_PROMPT_TEXT if needs_verify else None,
        )

    for m in _MED_LINE_RE.finditer(text):
        med_name = m.group(2).strip()
        strength = (m.group(3) or "").strip()
        freq = (m.group(4) or "").strip()
        if ("medication", m.start()) not in seen_keys:
            seen_keys.add(("medication", m.start()))
            traces.append(
                _build_trace(
                    "medication", med_name, strength or med_name, m.start(), m.end()
                )
            )
        if strength and ("strength", m.start(3)) not in seen_keys:
            seen_keys.add(("strength", m.start(3)))
            traces.append(
                _build_trace(
                    "strength", f"{med_name} strength", strength, m.start(3), m.end(3)
                )
            )
        if freq and ("frequency", m.start(4)) not in seen_keys:
            seen_keys.add(("frequency", m.start(4)))
            traces.append(
                _build_trace(
                    "frequency", f"{med_name} frequency", freq, m.start(4), m.end(4)
                )
            )

    for m in _DATE_RE.finditer(text):
        if ("date", m.start()) not in seen_keys:
            seen_keys.add(("date", m.start()))
            traces.append(
                _build_trace("date", "Document Date", m.group(0), m.start(), m.end())
            )

    for m in _LAB_VAL_RE.finditer(text):
        label = m.group(1).strip()
        val = m.group(2).strip()
        unit = (m.group(3) or "").strip() or None
        if len(label) < 2 or label.lower() in {"page", "part", "tab", "cap", "inj"}:
            continue
        if (
            unit
            or label.lower()
            in {
                "psa",
                "hba1c",
                "gleason",
                "bp",
                "esr",
                "wbc",
                "hemoglobin",
                "creatinine",
                "egfr",
            }
        ) and ("lab_value", m.start()) not in seen_keys:
            seen_keys.add(("lab_value", m.start()))
            traces.append(
                _build_trace("lab_value", label, val, m.start(), m.end(), unit=unit)
            )

    return traces


def enrich_medication_traces(
    medications: list[dict[str, Any]],
    raw_text: str,
    *,
    ocr_words: list[dict[str, Any]] | None = None,
    extraction_method: str = "plain_text",
    vlm_used: bool = False,
    base_confidence: float = 1.0,
) -> list[dict[str, Any]]:
    """Attach exact `source_span`, OCR field confidence, `needs_verification`, and `vlm_derived` onto medications."""
    source_tag = normalize_extraction_source(extraction_method, vlm_used)
    is_vlm = vlm_used or source_tag == "ollama_vlm"
    enriched: list[dict[str, Any]] = []

    for med in medications:
        item = dict(med)
        med_name = str(item.get("medicine_name") or item.get("name_raw") or "").strip()
        dosage = str(item.get("dosage") or "").strip()
        needle = f"{med_name} {dosage}".strip() or med_name

        if not item.get("source_span"):
            span = find_source_span(
                raw_text,
                needle,
                ocr_words=ocr_words,
                extraction_source=source_tag,
                vlm_derived=is_vlm,
                default_confidence=float(
                    item.get("confidence", base_confidence) or base_confidence
                ),
            )
            item["source_span"] = span.model_dump()

        span_conf = (item["source_span"] or {}).get("confidence")
        explicit_conf = float(
            item.get("confidence", base_confidence) or base_confidence
        )
        if span_conf is not None and ocr_words:
            field_conf = min(explicit_conf, float(span_conf))
        elif ocr_words is None and base_confidence < 1.0:
            field_conf = min(explicit_conf, base_confidence)
        else:
            field_conf = explicit_conf

        item["confidence"] = round(field_conf, 4)
        manually_verified = bool(item.get("manually_verified", False))
        needs_verify = (
            bool(item.get("needs_review")) or field_conf < OCR_VERIFY_THRESHOLD
        ) and not manually_verified

        item["manually_verified"] = manually_verified
        item["needs_review"] = needs_verify
        item["needs_verification"] = needs_verify
        item["verification_prompt"] = VERIFICATION_PROMPT_TEXT if needs_verify else None
        item["vlm_derived"] = bool(item.get("vlm_derived") or is_vlm)
        item["extraction_source"] = str(item.get("extraction_source") or source_tag)
        enriched.append(item)

    return enriched


def extract_source_numbers(text: str) -> set[str]:
    """Collect normalized numeric tokens appearing inside source text (including compound splits)."""
    nums: set[str] = set()
    for m in _NUMBER_RE.finditer(text or ""):
        raw = m.group(0)
        nums.add(raw)
        if "." in raw:
            stripped = raw.rstrip("0").rstrip(".")
            if stripped:
                nums.add(stripped)
        else:
            nums.add(str(int(raw)))
    # Also decompose compound expressions like 3+4=7 or 1-0-1
    for m in re.finditer(r"\d+(?:\.\d+)?", text or ""):
        raw = m.group(0)
        nums.add(raw)
        if "." in raw:
            stripped = raw.rstrip("0").rstrip(".")
            if stripped:
                nums.add(stripped)
    return nums


def cross_check_numbers(
    generated_text: str,
    source_text: str,
    *,
    extra_allowed_numbers: set[str] | None = None,
) -> tuple[str, list[str]]:
    """
    Deterministic check (Phase 4.3): any clinical numeric value mentioned in LLM text
    must appear in the extracted document number set (or safe structural/citation exclusions).
    Unmatched numbers are replaced with `[unverified number removed]` and flagged.
    """
    if not generated_text.strip():
        return generated_text, []

    allowed = extract_source_numbers(source_text)
    if extra_allowed_numbers:
        allowed |= extra_allowed_numbers

    # Mask Markdown heading numbers (e.g. `### 1. `) and bracket citation tags (`[nci:45164]`)
    protected_spans: list[tuple[int, int]] = []
    for m in _INLINE_CHUNK_TAG_RE.finditer(generated_text):
        protected_spans.append((m.start(), m.end()))
    for m in _HEADING_NUM_RE.finditer(generated_text):
        protected_spans.append((m.start(), m.end()))

    def _is_protected(start: int, end: int) -> bool:
        return any(ps <= start and end <= pe for ps, pe in protected_spans)

    warnings: list[str] = []
    replacements: list[tuple[int, int, str]] = []
    for m in _NUMBER_RE.finditer(generated_text):
        if _is_protected(m.start(), m.end()):
            continue
        raw = m.group(0)
        canonical = raw.rstrip("0").rstrip(".") if "." in raw else str(int(raw))
        if raw in allowed or canonical in allowed:
            continue
        # Allow reading-grade phrasing if explicitly part of standard template ("8th-grade")
        after = generated_text[m.end() : m.end() + 4].lower()
        if after.startswith(("th ", "th-", "st ", "nd ", "rd ")):
            continue
        warnings.append(
            f"Removed unverified numeric value '{raw}' not found in extracted document."
        )
        replacements.append((m.start(), m.end(), "[unverified number removed]"))

    if not replacements:
        return generated_text, []

    out_parts: list[str] = []
    cursor = 0
    for start, end, rep in replacements:
        out_parts.append(generated_text[cursor:start])
        out_parts.append(rep)
        cursor = end
    out_parts.append(generated_text[cursor:])
    return "".join(out_parts), warnings
