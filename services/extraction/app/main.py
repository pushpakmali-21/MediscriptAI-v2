import os
from typing import Any, cast

import pandas as pd
import spacy
from fastapi import Depends, FastAPI
from pydantic import BaseModel
from rapidfuzz import fuzz, process
from spacy.cli.download import download as spacy_download

from services.common.auth import require_internal_auth

from .dosage_normalizer import parse_dosage

app = FastAPI(title="Entity Extraction Service")

# Load brand mapping
brand_map: dict[str, str] = {}
brand_names: list[str] = []
try:
    df = pd.read_csv(os.path.join(os.path.dirname(__file__), "brand_mapping.csv"))
    for _, row in df.iterrows():
        b, g = str(row["brand_name"]).strip(), str(row["generic_name"]).strip()
        brand_map[b.lower()] = g
        brand_names.append(b.lower())
except (OSError, pd.errors.ParserError) as e:
    print(f"Warning: Could not load brand mapping: {e}")

# Load spaCy model
try:
    nlp = spacy.load(os.environ.get("SPACY_MODEL", "en_core_web_sm"))
except OSError:
    # Fallback to downloading if not present (in a real scenario, should be baked into Docker image)
    spacy_download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

# Add EntityRuler for basic entities (forms, routes, etc.)
ruler = nlp.add_pipe("entity_ruler", before="ner")
patterns = [
    {
        "label": "FORM",
        "pattern": [
            {
                "LOWER": {
                    "IN": [
                        "tab",
                        "tablet",
                        "cap",
                        "capsule",
                        "syr",
                        "syrup",
                        "inj",
                        "injection",
                        "drop",
                        "drops",
                    ]
                }
            }
        ],
    },
    {
        "label": "ROUTE",
        "pattern": [{"LOWER": {"IN": ["oral", "iv", "im", "po", "topical"]}}],
    },
]
# We could also add known brand names to patterns
for b in brand_names:
    patterns.append({"label": "DRUG", "pattern": [{"LOWER": b}]})

cast(Any, ruler).add_patterns(patterns)


class OCRLine(BaseModel):
    text: str
    bbox: list[list[float]]
    confidence: float
    page: int = 1
    words: list[dict[str, Any]] = []
    extraction_source: str | None = None
    vlm_derived: bool = False


class OCRExtractRequest(BaseModel):
    lines: list[OCRLine]
    overall_confidence: float
    extraction_source: str | None = None
    vlm_used: bool = False


class ExtractedMedication(BaseModel):
    name_raw: str
    name_normalized: str
    generic_name: str | None
    strength: str | None
    form: str | None
    route: str | None
    dosage: dict[str, Any]
    confidence: float
    source_line_bbox: list[list[float]] | None
    source_span: dict[str, Any] | None = None
    extraction_source: str = "easyocr"
    vlm_derived: bool = False
    needs_review: bool
    verification_prompt: str | None = None


class ExtractionResponse(BaseModel):
    medications: list[ExtractedMedication]
    diagnoses: list[str]
    general_notes: str


# Calibrated from eval/baseline_rev1.md: clean printed EasyOCR stays >= 0.80,
# whereas handwritten/noisy misreads sit under 0.75.
CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.75"))


def _compute_field_confidence(
    line: OCRLine, raw_name: str, strength: str | None
) -> float:
    """Compute per-field confidence from per-word OCR confidences when present."""
    if not line.words:
        return float(line.confidence)
    targets = [tok.lower() for tok in raw_name.split() if tok.strip()]
    if strength:
        targets.append(strength.lower())
    matched_confs = [
        float(w.get("confidence", line.confidence))
        for w in line.words
        if str(w.get("text", "")).strip().lower() in targets
    ]
    if matched_confs:
        return min(matched_confs)
    return float(line.confidence)


@app.get("/health")
def health_check():
    return {"service": "extraction", "status": "healthy"}


def map_brand_to_generic(raw_name: str) -> tuple[str, str | None]:
    # Fuzzy match raw_name to brand_names
    best_match = process.extractOne(raw_name.lower(), brand_names, scorer=fuzz.ratio)
    if best_match and best_match[1] >= 80:  # 80% similarity threshold
        matched_brand = best_match[0]
        return matched_brand.title(), brand_map.get(matched_brand)
    return raw_name, None


@app.post(
    "/extract",
    response_model=ExtractionResponse,
    dependencies=[Depends(require_internal_auth)],
)
def extract_entities(req: OCRExtractRequest):
    medications = []
    diagnoses = []
    general_notes = []

    # Sort lines top-to-bottom by bbox y-coordinate so that the 2-line window
    # (medicine line → dosage schedule line) works correctly regardless of the
    # order the OCR engine returned them.
    lines = sorted(req.lines, key=lambda l: l.bbox[0][1] if l.bbox else 0)

    # Process lines with a 2-line sliding window.
    # When line N is detected as a medicine line, line N+1 is checked for a
    # dosage schedule pattern and consumed (skipped as a standalone entity).
    skip_next: bool = False
    for line_idx, line in enumerate(lines):
        if skip_next:
            skip_next = False
            continue

        doc = nlp(line.text)

        # Check if it looks like a medication line
        is_medication = False
        raw_name = ""
        form = None
        route = None
        strength = None

        for ent in doc.ents:
            if ent.label_ == "DRUG":
                raw_name = ent.text
                is_medication = True
            elif ent.label_ == "FORM":
                form = ent.text
                is_medication = True
            elif ent.label_ == "ROUTE":
                route = ent.text
                is_medication = True

        # Heuristic for strength (e.g. 500mg)
        for token in doc:
            if "mg" in token.text.lower() or "ml" in token.text.lower():
                strength = token.text
                is_medication = True

        if not is_medication:
            # Maybe it's a diagnosis? Or just general notes.
            if "dx:" in line.text.lower() or "diagnosis:" in line.text.lower():
                diagnoses.append(line.text)
            else:
                general_notes.append(line.text)
            continue

        if not raw_name:
            # If no DRUG matched, use the first Noun Chunk as a fallback
            noun_chunks = list(doc.noun_chunks)
            if noun_chunks:
                raw_name = noun_chunks[0].text
            else:
                # If still empty, use the first word that's not form/strength
                words = [t.text for t in doc if t.text != form and t.text != strength]
                if words:
                    raw_name = words[0]
                else:
                    raw_name = line.text

        # Attempt brand mapping
        name_normalized, generic_name = map_brand_to_generic(raw_name)

        # 2-line sliding window: check the NEXT line for a dosage schedule.
        # If line N+1 exists and matches a schedule pattern, use it for dosage
        # and mark it as consumed (skip_next=True).
        dosage_text = line.text  # default: same line (poor quality)
        dosage_bbox = line.bbox
        if line_idx + 1 < len(lines):
            next_line = lines[line_idx + 1]
            dosage_info_next = parse_dosage(next_line.text)
            # Accept the next line as the dosage line if its confidence is
            # higher than the low-confidence default (0.2 means no match).
            if dosage_info_next.get("confidence", 0) > 0.2:
                dosage_text = next_line.text
                dosage_bbox = next_line.bbox
                skip_next = True

        dosage_info = parse_dosage(dosage_text)

        # Compute character offsets in stitched document text and per-field confidence
        full_doc_text = "\n".join(ln.text for ln in lines)
        line_offset = full_doc_text.find(line.text)
        start_char = max(line_offset, 0)
        end_char = start_char + len(line.text)

        name_conf = _compute_field_confidence(line, raw_name, strength)
        dose_conf = float(dosage_info.get("confidence") or 0.0)
        if skip_next and line_idx + 1 < len(lines):
            dose_line_conf = float(lines[line_idx + 1].confidence)
            combined_conf = min(name_conf, (dose_conf + dose_line_conf) / 2.0)
        else:
            combined_conf = (name_conf + dose_conf) / 2.0

        needs_review = combined_conf < CONFIDENCE_THRESHOLD
        vlm_derived = bool(
            line.vlm_derived or req.vlm_used or (line.extraction_source == "ollama_vlm")
        )
        extraction_source = (
            line.extraction_source
            or req.extraction_source
            or ("ollama_vlm" if vlm_derived else "easyocr")
        )

        medications.append(
            ExtractedMedication(
                name_raw=raw_name,
                name_normalized=name_normalized,
                generic_name=generic_name,
                strength=strength,
                form=form,
                route=route,
                dosage=dosage_info,
                confidence=round(combined_conf, 4),
                source_line_bbox=dosage_bbox,
                source_span={
                    "page": line.page,
                    "start_char": start_char,
                    "end_char": end_char,
                    "snippet": line.text,
                    "confidence": round(combined_conf, 4),
                    "extraction_source": extraction_source,
                    "vlm_derived": vlm_derived,
                },
                extraction_source=extraction_source,
                vlm_derived=vlm_derived,
                needs_review=needs_review,
                verification_prompt=(
                    "Please verify this value against your document"
                    if needs_review
                    else None
                ),
            )
        )

    return ExtractionResponse(
        medications=medications,
        diagnoses=diagnoses,
        general_notes=" ".join(general_notes),
    )
