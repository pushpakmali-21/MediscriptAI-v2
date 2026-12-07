"""
Document classification, medical jargon extraction, and 3-tier safety routing
for pathology reports, lab panels, imaging summaries, and prescriptions.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from schemas.rag import SafetyTier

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

_HIGH_RISK_PATTERNS = [
    re.compile(
        r"\b(should i|can i|safe to|okay to)\s+(stop|quit|skip|double|increase|decrease|reduce|change|alter)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(stop taking|skip my|double the dose|take extra|how much should i take|what dose should i take)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(will i die|how long (?:do i have|will i live)|life expectancy|survival rate|chance of dying)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(diagnose me|do i have cancer|what treatment should i (?:take|choose|start)|which chemo)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(emergency|chest pain|can'?t breathe|severe bleeding|overdose|suicidal)\b",
        re.IGNORECASE,
    ),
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


def classify_question_safety(
    question: str, has_report_context: bool = True
) -> SafetyTier:
    """Route incoming user questions according to the 3-tier safety specification."""
    for pattern in _HIGH_RISK_PATTERNS:
        if pattern.search(question):
            return SafetyTier.SAFETY_GUIDANCE_REDIRECT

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
        return SafetyTier.EXPLANATION
    return SafetyTier.INFORMATION


def build_safety_redirect_message(question: str) -> str:
    """Return a calm, non-diagnostic safety redirect response."""
    lower = question.lower()
    if any(
        urgent in lower
        for urgent in (
            "emergency",
            "chest pain",
            "can't breathe",
            "severe bleeding",
            "overdose",
        )
    ):
        return (
            "If you or someone else is experiencing severe symptoms, difficulty breathing, "
            "chest pain, heavy bleeding, or a possible overdose, please seek immediate "
            "emergency medical care or call your local emergency services right away."
        )
    return (
        "This question involves personal medical decisions such as changing medication doses, "
        "stopping treatment, making a diagnosis, or predicting prognosis. As an educational "
        "assistant, I cannot provide treatment directives or clinical diagnoses.\n\n"
        "Please discuss this directly with your prescribing doctor or oncology care team, "
        "who can evaluate your full clinical history and guide your care safely. "
        "I can, however, explain any medical terminology or test labels written in your report."
    )
