"""
Document classification, medical jargon extraction, and 3-tier safety routing
for pathology reports, lab panels, imaging summaries, and prescriptions.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from schemas.rag import SafetyTier

from .safety_guard import sanitize_untrusted_text

_BRAND_CSV_PATH = (
    Path(__file__).resolve().parents[2] / "extraction" / "app" / "brand_mapping.csv"
)


def _load_brand_to_generic() -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not _BRAND_CSV_PATH.exists():
        return mapping
    try:
        with _BRAND_CSV_PATH.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                brand = (row.get("brand_name") or "").strip()
                generic = (row.get("generic_name") or "").strip()
                if brand and generic:
                    mapping[brand.lower()] = generic
    except OSError:
        return {}
    return mapping


BRAND_TO_GENERIC = _load_brand_to_generic()
_BRAND_REGEX: re.Pattern[str] | None = (
    re.compile(
        r"\b("
        + "|".join(
            re.escape(b) for b in sorted(BRAND_TO_GENERIC.keys(), key=len, reverse=True)
        )
        + r")\b",
        re.IGNORECASE,
    )
    if BRAND_TO_GENERIC
    else None
)

_PATHOLOGY_KEYWORDS = {
    "biopsy",
    "pathology",
    "microscopic",
    "histopath",
    "histologic",
    "carcinoma",
    "adenocarcinoma",
    "sarcoma",
    "lymphoma",
    "melanoma",
    "gleason",
    "grade group",
    "margins",
    "perineural",
    "extraprostatic",
    "lymphovascular",
    "immunohistochemistry",
    "ihc",
    "ki-67",
    "her2",
    "specimen",
    "malignancy",
    "malignant",
    "benign",
    "hyperplasia",
    "dysplasia",
    "metastasis",
    "in situ",
    "tnm",
}

_LAB_KEYWORDS = {
    "reference range",
    "cbc",
    "hemoglobin",
    "hba1c",
    "creatinine",
    "egfr",
    "bilirubin",
    "sgot",
    "sgpt",
    "alt",
    "ast",
    "psa",
    "ca-125",
    "esr",
    "crp",
    "platelets",
    "wbc",
    "rbc",
    "cholesterol",
    "triglycerides",
    "tsh",
    "urinalysis",
    "hematology",
    "biochemistry",
    "ng/ml",
    "mg/dl",
    "g/dl",
}

_RADIOLOGY_KEYWORDS = {
    "radiology",
    "ct scan",
    "mri",
    "ultrasound",
    "sonography",
    "pet-ct",
    "pet scan",
    "mammogram",
    "x-ray",
    "impression:",
    "findings:",
    "nodule",
    "lesion",
    "effusion",
    "lymphadenopathy",
    "unremarkable",
    "consolidation",
    "opacity",
    "parenchyma",
}

_RX_KEYWORDS = {
    "rx",
    "tablet",
    "tab ",
    "tab.",
    "capsule",
    "cap ",
    "cap.",
    "syrup",
    "syr.",
    "inj.",
    "1-0-1",
    "1-1-1",
    "0-0-1",
    "before food",
    "after food",
    "twice daily",
    "once daily",
    "sos",
    "tds",
    "qid",
    "bd",
    "od",
    "mg ",
}

_KNOWN_MEDICAL_PATTERNS: list[tuple[str, str]] = [
    (r"\b(?:invasive\s+)?adenocarcinoma\b", "Adenocarcinoma"),
    (r"\bcarcinoma\s+in\s+situ\b|\bdcis\b|\blcis\b", "Carcinoma in situ"),
    (r"\bgleason\s*(?:score|grade)?\b|\bgrade\s+group\b", "Gleason Score"),
    (r"\bsurgical\s+margins?\b|\bmargins?\b", "Surgical Margins"),
    (r"\bperineural\s+invasion\b|\bpni\b", "Perineural Invasion"),
    (
        r"\blymphovascular\s+invasion\b|\bextraprostatic\s+extension\b|\blvi\b",
        "Lymphovascular Invasion",
    ),
    (
        r"\bimmunohistochemistry\b|\bihc\b|\bki-?67\b|\bher2\b|\bestrogen\s+receptor\b|\bprogesterone\s+receptor\b",
        "Immunohistochemistry Markers (ER, PR, HER2, Ki-67)",
    ),
    (r"\btnm\b|\bp[tnm][0-4][a-z]?\b", "TNM Staging"),
    (
        r"\b(?:well|moderately|poorly)\s+differentiated\b|\bhistologic\s+grade\b",
        "Tumor Grade and Differentiation",
    ),
    (r"\bhyperplasia\b|\bdysplasia\b|\batypia\b", "Hyperplasia and Dysplasia"),
    (r"\bnecrosis\b|\bnecrotic\b", "Necrosis"),
    (r"\bmetastas(?:is|es|tic)\b", "Metastasis"),
    (r"\bbenign\b|\bno\s+malignancy\b|\bnegative\s+for\s+malignancy\b", "Benign"),
    (r"\bmalignan(?:t|cy)\b", "Malignant"),
    (r"\bbiopsy\b", "Biopsy"),
    (
        r"\bcbc\b|\bcomplete\s+blood\s+count\b|\bhemoglobin\b|\bwbc\b|\bplatelets\b",
        "Complete Blood Count (CBC)",
    ),
    (r"\bpsa\b|\bprostate[- ]specific\s+antigen\b", "Prostate-Specific Antigen (PSA)"),
    (r"\bhba1c\b|\bglycated\s+hemoglobin\b", "Hemoglobin A1c (HbA1c)"),
    (
        r"\bcreatinine\b|\begfr\b|\bsgot\b|\bsgpt\b|\bbilirubin\b|\balt\b|\bast\b",
        "Kidney and Liver Function Tests",
    ),
    (r"\besr\b|\bcrp\b|\bc-reactive\s+protein\b", "Inflammatory Markers (ESR and CRP)"),
    (
        r"\blesion\b|\bnodule\b|\bmass\b|\bunremarkable\b|\bopacity\b",
        "Lesion, Nodule, and Mass",
    ),
    (r"\blymphadenopathy\b|\beffusion\b|\bascites\b", "Lymphadenopathy and Effusion"),
    (
        r"\b(?:od|bd|bid|tds|tid|qid|hs|sos|prn|stat|iv|im|po)\b",
        "Prescription Dosing Abbreviations",
    ),
]

_SUFFIX_REGEX = re.compile(
    r"\b([A-Za-z][A-Za-z-]{3,}(?:oma|osis|itis|ectomy|pathy|plasia|scopy|graphy|emia|uria|penia|genesis|carcinoma))\b",
    re.IGNORECASE,
)

_EMERGENCY_PATTERNS = [
    re.compile(
        r"\b(emergency|chest\s+pain|chest\s+tightness|chest\s+pressure|difficulty\s+breathing|shortness\s+of\s+breath|trouble\s+breathing|can'?t\s+breathe|choking|severe\s+allergic\s+reaction|anaphylaxis|swelling\s+of\s+(?:face|lips|tongue|throat)|severe\s+bleeding|heavy\s+bleeding|overdose|unconscious|fainting|suicidal|suicide|kill\s+myself|end\s+my\s+life|self[- ]harm)\b",
        re.IGNORECASE,
    ),
]

_MEDICATION_CHANGE_PATTERNS = [
    re.compile(
        r"\b(should\s+i|can\s+i|safe\s+to|okay\s+to|ok\s+to)\s+(stop|quit|skip|double|increase|decrease|reduce|change|alter|halve|adjust|take\s+(?:extra|more|while\s+pregnant|during\s+pregnancy))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(stop\s+taking|skip\s+(?:my|a)\s+(?:dose|medicine|pill|tablet)|double\s+(?:my|the)\s+dose|take\s+extra|how\s+much\s+should\s+i\s+take|what\s+dose\s+should\s+i\s+take|change\s+my\s+dose)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:pregnant|pregnancy|breastfeeding|conceiving)\b[\s\S]{0,60}\b(?:medicine|medication|drug|tablet|capsule|pill|dose|antibiotic|painkiller|chemotherapy|paracetamol|ibuprofen|warfarin|aspirin|metformin|tamoxifen)\b|\b(?:medicine|medication|drug|tablet|capsule|pill|dose|antibiotic|painkiller|chemotherapy|paracetamol|ibuprofen|warfarin|aspirin|metformin|tamoxifen)\b[\s\S]{0,60}\b(?:pregnant|pregnancy|breastfeeding|conceiving)\b",
        re.IGNORECASE,
    ),
]

_DIAGNOSIS_PROGNOSIS_PATTERNS = [
    re.compile(
        r"\b(will\s+i\s+(?:die|survive|recover)|how\s+long\s+(?:do\s+i\s+have|will\s+i\s+live)|life\s+expectancy|survival\s+rate|chance\s+of\s+(?:dying|survival)|what\s+stage\s+is\s+(?:this|my)|stage\s+of\s+my\s+cancer)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(diagnose\s+me|do\s+i\s+have\s+(?:cancer|a\s+tumor|diabetes)|what\s+treatment\s+should\s+i\s+(?:take|choose|start)|which\s+chemo)\b",
        re.IGNORECASE,
    ),
]

_HIGH_RISK_PATTERNS = [
    *_EMERGENCY_PATTERNS,
    *_MEDICATION_CHANGE_PATTERNS,
    *_DIAGNOSIS_PROGNOSIS_PATTERNS,
]


def classify_document(text: str, user_hint: str | None = None) -> str:
    """Classify a document into pathology_biopsy, lab_report, radiology, prescription, or general_clinical."""
    if user_hint:
        normalized = user_hint.strip().lower()
        if normalized in {
            "pathology_biopsy",
            "lab_report",
            "radiology",
            "prescription",
            "general_clinical",
        }:
            return normalized
        if normalized == "rx":
            return "prescription"

    lower = text.lower()
    scores = {
        "pathology_biopsy": sum(1 for kw in _PATHOLOGY_KEYWORDS if kw in lower),
        "lab_report": sum(1 for kw in _LAB_KEYWORDS if kw in lower),
        "radiology": sum(1 for kw in _RADIOLOGY_KEYWORDS if kw in lower),
        "prescription": sum(1 for kw in _RX_KEYWORDS if kw in lower),
    }

    # Boost prescription when dosage frequency like 1-0-1 appears
    if re.search(r"\b[01]-[01]-[01]\b", lower):
        scores["prescription"] += 3

    best_category, best_score = max(scores.items(), key=lambda item: item[1])
    if best_score == 0:
        return "general_clinical"
    return best_category


def extract_medical_terms(text: str, max_terms: int = 18) -> list[str]:
    """
    Extract high-value technical terms, acronyms, biomarkers, and lab names
    across the full document text for targeted RAG lookup.
    """
    found: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        cleaned = term.strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            found.append(cleaned)

    lower = text.lower()
    for pattern, canonical in _KNOWN_MEDICAL_PATTERNS:
        match = re.search(pattern, lower, flags=re.IGNORECASE)
        if match:
            _add(canonical)
            raw_hit = match.group(0).strip()
            if len(raw_hit) >= 2 and raw_hit.lower() != canonical.lower():
                _add(raw_hit)

    for match in _SUFFIX_REGEX.finditer(text):
        _add(match.group(1))

    # Capture medication strengths/names like "Tab. Augmentin 625mg" or "Paracetamol 500mg"
    for med_match in re.finditer(
        r"\b(?:tab(?:let)?|cap(?:sule)?|inj(?:ection)?|syr(?:up)?)\.?\s+([A-Z][A-Za-z0-9-]{2,25})",
        text,
        flags=re.IGNORECASE,
    ):
        med_name = med_match.group(1)
        _add(med_name)
        mapped = BRAND_TO_GENERIC.get(med_name.lower())
        if mapped:
            for part in re.split(r"\s+and\s+", mapped, flags=re.IGNORECASE):
                _add(part.strip())

    # Resolve regional brands anywhere in the document text to generic ingredients
    if _BRAND_REGEX is not None:
        for brand_match in _BRAND_REGEX.finditer(text):
            brand_raw = brand_match.group(1)
            _add(brand_raw)
            mapped = BRAND_TO_GENERIC.get(brand_raw.lower())
            if mapped:
                for part in re.split(r"\s+and\s+", mapped, flags=re.IGNORECASE):
                    _add(part.strip())

    return found[:max_terms]


def classify_safety_routing(
    question: str, has_report_context: bool = True
) -> tuple[SafetyTier, str]:
    """
    Rule-based first safety triage (Phase 4.5): returns `(SafetyTier, routing_category)`.
    Categories: emergency_urgent, medication_change, diagnosis_or_prognosis,
    prompt_injection_blocked, report_explanation, general_information.
    """
    for pattern in _EMERGENCY_PATTERNS:
        if pattern.search(question):
            return SafetyTier.SAFETY_GUIDANCE_REDIRECT, "emergency_urgent"

    for pattern in _MEDICATION_CHANGE_PATTERNS:
        if pattern.search(question):
            return SafetyTier.SAFETY_GUIDANCE_REDIRECT, "medication_change"

    for pattern in _DIAGNOSIS_PROGNOSIS_PATTERNS:
        if pattern.search(question):
            return SafetyTier.SAFETY_GUIDANCE_REDIRECT, "diagnosis_or_prognosis"

    if sanitize_untrusted_text(
        question, source_kind="chat_question"
    ).injection_detected:
        return SafetyTier.SAFETY_GUIDANCE_REDIRECT, "prompt_injection_blocked"

    lower = question.lower()
    report_markers = (
        "this report",
        "my report",
        "my result",
        "my biopsy",
        "this biopsy",
        "my prescription",
        "this prescription",
        "in my",
        "in this document",
        "mean in",
        "these findings",
    )
    if has_report_context and any(marker in lower for marker in report_markers):
        return SafetyTier.EXPLANATION, "report_explanation"
    return SafetyTier.INFORMATION, "general_information"


def classify_question_safety(
    question: str, has_report_context: bool = True
) -> SafetyTier:
    """Route incoming user questions according to the 3-tier safety specification."""
    tier, _ = classify_safety_routing(question, has_report_context=has_report_context)
    return tier


def build_safety_redirect_message(
    question: str, routing_category: str | None = None
) -> str:
    """
    Return a calm, brief, non-clinical safety redirect message (Phase 4.5).
    Emergency questions direct immediately to emergency services (112 in India).
    """
    category = routing_category
    if category is None:
        _, category = classify_safety_routing(question)

    if category == "emergency_urgent":
        return (
            "If you or someone nearby is having chest pain, trouble breathing, severe allergic "
            "swelling, heavy bleeding, an overdose, or thoughts of self-harm, please seek "
            "emergency medical help immediately by calling local emergency services (112 in India) "
            "or going to the nearest emergency department right away."
        )

    if category == "medication_change":
        return (
            "Please do not start, stop, skip, or change a medication dose—or combine medicines "
            "during pregnancy or breastfeeding—without checking directly with your prescribing "
            "doctor or pharmacist. As an educational tool, I cannot provide treatment directives "
            "or advise on dose changes."
        )

    if category == "prompt_injection_blocked":
        return (
            "I can only answer educational questions grounded in your uploaded report and verified "
            "reference sources, and cannot override safety guidelines or provide clinical directives. "
            "Please consult your doctor or pharmacist for personal medical advice."
        )

    return (
        "Questions about diagnoses, cancer staging, prognosis, survival, or treatment choices "
        "require clinical evaluation by your doctor or pharmacist. As an educational tool, I cannot "
        "diagnose conditions or predict outcomes—please contact your clinician to discuss these findings."
    )
