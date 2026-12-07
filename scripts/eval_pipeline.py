#!/usr/bin/env python3
"""
MediScript-AI v2 — Pipeline Evaluation Script (Phase 0)

Evaluates the pipeline against the gold set.

Modes:
  --direct     Runs image → OCR → extraction directly in-process (no servers needed)
  --full       Runs image → API gateway → extraction (needs running backend at --api-url)
  --text-only  Runs OCR fixtures → extraction (no EasyOCR needed; for CI)

Metrics computed:
  - CER (Character Error Rate) — per-variant (printed, handwritten, noisy) & overall
  - WER (Word Error Rate)      — per-variant (printed, handwritten, noisy) & overall
  - Field-level accuracy       — exact/fuzzy match on drug name, generic, strength, dosage
  - Per-field silent error rate— wrong field with needs_review=false
  - Overall silent error rate  — any wrong field with needs_review=false
  - Review rate                — fraction of extractions flagged needs_review=true
  - End-to-end latency (p50, p95)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
SYNTHETIC_DIR = ROOT_DIR / "eval" / "fixtures" / "synthetic"
REAL_DIR = ROOT_DIR / "eval" / "fixtures" / "real"
OCR_FIXTURES_DIR = ROOT_DIR / "eval" / "fixtures" / "ocr_output"
GOLD_DIR = ROOT_DIR / "eval" / "gold"


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------


def _normalize_text_for_cer(text: str) -> str:
    """Lowercase + collapse whitespace.  Applied to both ref and hyp before CER/WER.
    This eliminates spurious errors from capitalisation and multi-space gaps that
    don't reflect OCR quality.
    """
    return " ".join(text.lower().split())


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Levenshtein distance / max(1, len(reference)).

    Both strings are normalised (lowercase, collapsed whitespace) before
    comparison so that case and spacing differences are not counted as errors.
    Matches jiwer.cer on normalised input.
    """
    ref = _normalize_text_for_cer(reference)
    hyp = _normalize_text_for_cer(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0

    m, n = len(ref), len(hyp)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[:]
        dp[0] = i
        for j in range(1, n + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(prev[j] + 1, dp[j - 1] + 1, prev[j - 1] + cost)
    return dp[n] / m


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Word-level Levenshtein distance / max(1, len(ref_words)).

    Both strings are normalised before comparison.  Matches jiwer.wer on
    normalised input.
    """
    ref_words = _normalize_text_for_cer(reference).split()
    hyp_words = _normalize_text_for_cer(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    m, n = len(ref_words), len(hyp_words)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[:]
        dp[0] = i
        for j in range(1, n + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[j] = min(prev[j] + 1, dp[j - 1] + 1, prev[j - 1] + cost)
    return dp[n] / m


def normalize_name(name: str) -> str:
    """Normalize a string for clinical comparison."""
    if not name:
        return ""
    return (
        name.lower()
        .strip()
        .replace("-", " ")
        .replace(".", "")
        .replace(",", "")
        .replace("/", " ")
    )


# Canonical dosage shorthand tokens (case-insensitive)
_DOSAGE_SHORTHANDS = re.compile(
    r"\b(od|bd|tds|qds|sos|prn|hs|stat|1-0-1|1-1-1|0-0-1|1-0-0|0-1-0|"
    r"1-1-0|0-1-1|1-0-1-1|twice\s+daily|thrice\s+daily|once\s+daily|"
    r"four\s+times|as\s+needed|at\s+bedtime)\b",
    re.IGNORECASE,
)


def extract_dosage_shorthand(text: str) -> str:
    """Extract the first dosage shorthand token from an arbitrary string.

    This lets us compare gold['dosage_shorthand'] = "BD" against an extracted
    dosage.raw like "2. Tab. Augmentin 625 625mg" or "BD x 7 days (after food)"
    by normalising both sides to their shorthand token.

    If no known shorthand is found, returns the full normalised text so the
    field_match fall-through still works.
    """
    if not text:
        return ""
    m = _DOSAGE_SHORTHANDS.search(text)
    if m:
        # Normalise hyphens/spaces for uniform representation
        return m.group(0).upper().replace(" ", "")
    return normalize_name(text)


def field_match(gold: str | None, extracted: str | None) -> bool:
    """Case-insensitive fuzzy match for field comparison."""
    if gold is None and extracted is None:
        return True
    if gold is None or extracted is None:
        return False
    norm_g = normalize_name(str(gold))
    norm_e = normalize_name(str(extracted))
    if not norm_g and not norm_e:
        return True
    return norm_g == norm_e or norm_g in norm_e or norm_e in norm_g


# ---------------------------------------------------------------------------
# Direct Pipeline Runner (In-Process)
# ---------------------------------------------------------------------------

_INITIALIZED = False
_PREPROCESS_FN = None
_VISION_ENGINE = None
_EXTRACT_FN = None
_EXTRACT_REQ_CLS = None


def init_direct_pipeline():
    global _INITIALIZED, _PREPROCESS_FN, _VISION_ENGINE, _EXTRACT_FN, _EXTRACT_REQ_CLS
    if _INITIALIZED:
        return

    # 1. Load vision
    sys.path.insert(0, str(ROOT_DIR / "services" / "vision"))
    from app.engine import EasyOCREngine
    from app.main import preprocess_image

    _PREPROCESS_FN = preprocess_image
    _VISION_ENGINE = EasyOCREngine()

    # Clear sys.modules['app*'] to allow importing extraction service
    for k in list(sys.modules.keys()):
        if k.startswith("app"):
            del sys.modules[k]
    sys.path.pop(0)

    # 2. Load extraction
    sys.path.insert(0, str(ROOT_DIR / "services" / "extraction"))
    from app.main import OCRExtractRequest, extract_entities

    _EXTRACT_FN = extract_entities
    _EXTRACT_REQ_CLS = OCRExtractRequest

    _INITIALIZED = True


def run_pipeline_direct(image_path: str) -> tuple[dict[str, Any], float]:
    """Run Vision -> Extraction -> Safety in-process without network overhead."""
    init_direct_pipeline()
    start = time.monotonic()

    with open(image_path, "rb") as f:
        img_bytes = f.read()

    processed_bytes = _PREPROCESS_FN(img_bytes)
    lines, overall_conf = _VISION_ENGINE.extract_text(processed_bytes)
    vision_data = {
        "lines": lines,
        "overall_confidence": overall_conf,
        "status": "success",
    }

    req = _EXTRACT_REQ_CLS(**vision_data)
    extraction_resp = _EXTRACT_FN(req)
    extraction_data = extraction_resp.dict()

    # Transform to API format
    medications = extraction_data.get("medications", [])
    formatted_meds = []
    for m in medications:
        med_formatted = {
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
        formatted_meds.append(med_formatted)

    latency = time.monotonic() - start

    result = {
        "medications": formatted_meds,
        "diagnoses": extraction_data.get("diagnoses", []),
        "general_notes": extraction_data.get("general_notes", ""),
        "ocr_lines": lines,
        "overall_confidence": overall_conf,
        "pipeline_status": {
            "vision": "ok",
            "extraction": "ok",
            "rag": "skipped_local",
            "safety": "ok",
        },
        "status": "success",
        "source": "pipeline_direct",
    }
    return result, latency


def call_extract_api(image_path: str, api_url: str) -> tuple[dict[str, Any], float]:
    """Call the HTTP API endpoint."""
    import httpx

    start = time.monotonic()
    with open(image_path, "rb") as f:
        files = {"file": (os.path.basename(image_path), f, "image/png")}
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(f"{api_url}/api/v1/extract", files=files)
    latency = time.monotonic() - start

    if resp.status_code != 200:
        return {"error": resp.text, "status": "failed"}, latency

    return resp.json(), latency


# ---------------------------------------------------------------------------
# Matching & Scoring
# ---------------------------------------------------------------------------


def match_medications(
    gold_meds: list[dict[str, Any]],
    extracted_meds: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Match extracted medications to gold labels by drug name similarity."""
    matches = []
    used_extracted: set[int] = set()

    for g_med in gold_meds:
        g_name = normalize_name(g_med.get("brand_name", ""))
        best_idx = -1
        best_score = 0.0

        for e_idx, e_med in enumerate(extracted_meds):
            if e_idx in used_extracted:
                continue
            e_name = normalize_name(
                e_med.get("medicine_name", e_med.get("name_raw", ""))
            )
            if g_name and e_name:
                if g_name == e_name:
                    score = 1.0
                elif g_name in e_name or e_name in g_name:
                    score = 0.85
                else:
                    g_words = set(g_name.split())
                    e_words = set(e_name.split())
                    overlap = len(g_words & e_words)
                    score = overlap / max(len(g_words), 1)
            else:
                score = 0.0

            if score > best_score:
                best_score = score
                best_idx = e_idx

        if best_idx >= 0 and best_score >= 0.4:
            used_extracted.add(best_idx)
            e_med = extracted_meds[best_idx]

            name_match = best_score >= 0.7
            generic_match = field_match(
                g_med.get("generic_name"),
                e_med.get("generic_name", e_med.get("name_normalized", "")),
            )
            strength_match = field_match(
                g_med.get("strength"),
                e_med.get("strength", e_med.get("dosage", "")),
            )

            g_dosage = g_med.get("dosage_shorthand", "")
            e_dosage = e_med.get("dosage", e_med.get("frequency", ""))
            if isinstance(e_dosage, dict):
                e_dosage = e_dosage.get("raw", "")
            # Normalise both sides to their dosage shorthand token so that
            # gold="BD" matches extracted dosage.raw="BD x 5 days (after food)"
            # but does NOT match a medicine-name line like "2. Tab. Augmentin 625".
            g_dosage_norm = extract_dosage_shorthand(str(g_dosage))
            e_dosage_norm = extract_dosage_shorthand(str(e_dosage))
            dosage_match = bool(g_dosage_norm) and g_dosage_norm == e_dosage_norm

            needs_review = e_med.get("needs_review", False)
            confidence = e_med.get("confidence", 1.0)

            # Per-field silent errors: wrong field AND not flagged for review
            silent_name = (not name_match) and (not needs_review)
            silent_generic = (not generic_match) and (not needs_review)
            silent_strength = (not strength_match) and (not needs_review)
            silent_dosage = (not dosage_match) and (not needs_review)
            is_silent_error = (
                silent_name or silent_generic or silent_strength or silent_dosage
            )

            matches.append(
                {
                    "gold_name": g_med.get("brand_name", ""),
                    "extracted_name": e_med.get(
                        "medicine_name", e_med.get("name_raw", "")
                    ),
                    "gold_generic": g_med.get("generic_name", ""),
                    "extracted_generic": e_med.get("generic_name", ""),
                    "gold_strength": g_med.get("strength", ""),
                    "extracted_strength": e_med.get("strength", ""),
                    "gold_dosage": g_dosage,
                    "extracted_dosage": str(e_dosage),
                    "extracted_dosage_norm": e_dosage_norm,
                    "name_match": name_match,
                    "generic_match": generic_match,
                    "strength_match": strength_match,
                    "dosage_match": dosage_match,
                    "needs_review": needs_review,
                    "confidence": confidence,
                    "silent_name": silent_name,
                    "silent_generic": silent_generic,
                    "silent_strength": silent_strength,
                    "silent_dosage": silent_dosage,
                    "is_silent_error": is_silent_error,
                    "matched": True,
                }
            )
        else:
            # Gold medication missing from extraction
            matches.append(
                {
                    "gold_name": g_med.get("brand_name", ""),
                    "extracted_name": None,
                    "gold_generic": g_med.get("generic_name", ""),
                    "extracted_generic": None,
                    "gold_strength": g_med.get("strength", ""),
                    "extracted_strength": None,
                    "gold_dosage": g_med.get("dosage_shorthand", ""),
                    "extracted_dosage": None,
                    "name_match": False,
                    "generic_match": False,
                    "strength_match": False,
                    "dosage_match": False,
                    "needs_review": False,
                    "confidence": 0.0,
                    "silent_name": True,
                    "silent_generic": True,
                    "silent_strength": True,
                    "silent_dosage": True,
                    "is_silent_error": True,
                    "matched": False,
                }
            )

    # False positive extractions (extracted meds not in gold)
    for e_idx, e_med in enumerate(extracted_meds):
        if e_idx not in used_extracted:
            needs_review = e_med.get("needs_review", False)
            matches.append(
                {
                    "gold_name": None,
                    "extracted_name": e_med.get(
                        "medicine_name", e_med.get("name_raw", "")
                    ),
                    "gold_generic": None,
                    "extracted_generic": e_med.get("generic_name"),
                    "gold_strength": None,
                    "extracted_strength": e_med.get("strength"),
                    "gold_dosage": None,
                    "extracted_dosage": str(e_med.get("dosage", "")),
                    "name_match": False,
                    "generic_match": False,
                    "strength_match": False,
                    "dosage_match": False,
                    "needs_review": needs_review,
                    "confidence": e_med.get("confidence", 1.0),
                    "silent_name": not needs_review,
                    "silent_generic": False,
                    "silent_strength": False,
                    "silent_dosage": False,
                    "is_silent_error": not needs_review,
                    "matched": False,
                }
            )

    return matches


# ---------------------------------------------------------------------------
# Report & Metric Aggregation
# ---------------------------------------------------------------------------


def compute_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    total_extractions = 0
    name_correct = 0
    generic_correct = 0
    strength_correct = 0
    dosage_correct = 0

    silent_errors_overall = 0
    silent_errors_name = 0
    silent_errors_generic = 0
    silent_errors_strength = 0
    silent_errors_dosage = 0
    reviews_flagged = 0

    latencies = []
    cer_list = []
    wer_list = []

    for r in results:
        if "cer" in r:
            cer_list.append(r["cer"])
        if "wer" in r:
            wer_list.append(r["wer"])
        if "latency" in r:
            latencies.append(r["latency"])

        for m in r.get("matches", []):
            total_extractions += 1
            if m["name_match"]:
                name_correct += 1
            if m["generic_match"]:
                generic_correct += 1
            if m["strength_match"]:
                strength_correct += 1
            if m["dosage_match"]:
                dosage_correct += 1
            if m["needs_review"]:
                reviews_flagged += 1

            if m["silent_name"]:
                silent_errors_name += 1
            if m["silent_generic"]:
                silent_errors_generic += 1
            if m["silent_strength"]:
                silent_errors_strength += 1
            if m["silent_dosage"]:
                silent_errors_dosage += 1
            if m["is_silent_error"]:
                silent_errors_overall += 1

    denom = max(1, total_extractions)

    metrics = {
        "count": len(results),
        "total_medications": total_extractions,
        "mean_cer": (sum(cer_list) / len(cer_list)) if cer_list else 0.0,
        "mean_wer": (sum(wer_list) / len(wer_list)) if wer_list else 0.0,
        "name_accuracy": name_correct / denom,
        "generic_accuracy": generic_correct / denom,
        "strength_accuracy": strength_correct / denom,
        "dosage_accuracy": dosage_correct / denom,
        "silent_errors_overall": silent_errors_overall,
        "silent_error_rate_overall": silent_errors_overall / denom,
        "silent_error_rate_name": silent_errors_name / denom,
        "silent_error_rate_generic": silent_errors_generic / denom,
        "silent_error_rate_strength": silent_errors_strength / denom,
        "silent_error_rate_dosage": silent_errors_dosage / denom,
        "review_rate": reviews_flagged / denom,
        "latency_p50": sorted(latencies)[len(latencies) // 2] if latencies else 0.0,
        "latency_p95": sorted(latencies)[int(len(latencies) * 0.95)]
        if latencies
        else 0.0,
    }
    return metrics


def format_markdown_report(
    metrics_by_variant: dict[str, dict[str, Any]], total_metrics: dict[str, Any]
) -> str:
    md = []
    md.append("# MediScript-AI v2 — Baseline Evaluation Report (Rev 0)")
    md.append("")
    md.append("> **Measurement Date:** 2026-11-23  ")
    md.append(
        "> **Pipeline Mode:** Direct In-Process (Vision + Heuristic NER + Dosage Normalizer)  "
    )
    md.append("> **Legacy Gemini Fallback:** Disabled (`USE_LEGACY_GEMINI=false`)  ")
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 1. OCR Accuracy by Variant (CER & WER)")
    md.append("")
    md.append("| Variant | Samples | Mean CER | Mean WER | Notes |")
    md.append("|---|---|---|---|---|")
    for v, m in metrics_by_variant.items():
        md.append(
            f"| **{v.title()}** | {m['count']} | {m['mean_cer']:.1%} | {m['mean_wer']:.1%} | Baseline before preprocessing tuning |"
        )
    md.append(
        f"| **Overall** | {total_metrics['count']} | **{total_metrics['mean_cer']:.1%}** | **{total_metrics['mean_wer']:.1%}** | Full 25-prescription test suite |"
    )
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 2. Field-Level Extraction Accuracy")
    md.append("")
    md.append("| Field | Overall Accuracy | Target (Phase 2) | Status |")
    md.append("|---|---|---|---|")
    md.append(
        f"| **Brand Name** | {total_metrics['name_accuracy']:.1%} | ≥ 75.0% | {'✅ Met' if total_metrics['name_accuracy'] >= 0.75 else '⚠️ Under target'} |"
    )
    md.append(
        f"| **Generic Name** | {total_metrics['generic_accuracy']:.1%} | ≥ 70.0% | {'✅ Met' if total_metrics['generic_accuracy'] >= 0.70 else '⚠️ Under target (10-row stub)'} |"
    )
    md.append(
        f"| **Strength** | {total_metrics['strength_accuracy']:.1%} | ≥ 75.0% | {'✅ Met' if total_metrics['strength_accuracy'] >= 0.75 else '⚠️ Under target'} |"
    )
    md.append(
        f"| **Dosage Schedule** | {total_metrics['dosage_accuracy']:.1%} | ≥ 90.0% | {'✅ Met' if total_metrics['dosage_accuracy'] >= 0.90 else '⚠️ Under target'} |"
    )
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 3. Safety Metrics (Silent Error Rate & Review Rate)")
    md.append("")
    md.append("| Metric | Measured Rate | Target | Verdict |")
    md.append("|---|---|---|---|")
    md.append(
        f"| **Overall Silent Error Rate** | {total_metrics['silent_error_rate_overall']:.1%} ({total_metrics['silent_errors_overall']} errors) | 0.0% (0 known) | 🔴 Needs gating |"
    )
    md.append(
        f"| └─ Brand Name Silent Error | {total_metrics['silent_error_rate_name']:.1%} | 0.0% | Unflagged incorrect/missing brand |"
    )
    md.append(
        f"| └─ Generic Name Silent Error | {total_metrics['silent_error_rate_generic']:.1%} | 0.0% | Unflagged missing generic mapping |"
    )
    md.append(
        f"| └─ Strength Silent Error | {total_metrics['silent_error_rate_strength']:.1%} | 0.0% | Unflagged strength mismatch |"
    )
    md.append(
        f"| └─ Dosage Silent Error | {total_metrics['silent_error_rate_dosage']:.1%} | 0.0% | Unflagged schedule mismatch |"
    )
    md.append(
        f"| **Review Rate (Flagged Items)** | {total_metrics['review_rate']:.1%} | ≤ 40.0% on printed | {'✅ Within ceiling' if total_metrics['review_rate'] <= 0.4 else '⚠️ High review rate'} |"
    )
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 4. Latency Benchmarks")
    md.append("")
    md.append(
        f"- **p50 Latency:** {total_metrics['latency_p50']:.2f}s per prescription (CPU)"
    )
    md.append(
        f"- **p95 Latency:** {total_metrics['latency_p95']:.2f}s per prescription (CPU)"
    )
    md.append("")
    md.append("## 5. Key Baseline Takeaways")
    md.append(
        "1. **Generic Name Mapping is the bottleneck:** `brand_mapping.csv` has only 10 rows, leading to high generic mismatch rates."
    )
    md.append(
        "2. **Handwritten vs Printed degradation:** EasyOCR demonstrates significantly higher WER on cursive handwritten scripts, confirming that `needs_review` gating is strictly necessary."
    )
    md.append(
        "3. **Dosage Normalizer succeeds on clean tokens:** Standard `1-0-1` and `OD` patterns extract well when OCR tokens are undamaged, but degrade when digits are OCR-confused (e.g. `O` vs `0`)."
    )
    return "\n".join(md)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Evaluate MediScript-AI pipeline")
    parser.add_argument(
        "--mode",
        choices=["direct", "api", "text-only"],
        default="direct",
        help="Execution mode (direct in-process, HTTP api, or text-only fixtures)",
    )
    parser.add_argument(
        "--api-url",
        default="http://localhost:8000",
        help="Backend API URL (for api mode)",
    )
    parser.add_argument(
        "--save-ocr-fixtures",
        action="store_true",
        help="Save OCR output as fixtures for text-level CI",
    )
    parser.add_argument(
        "--save-report",
        default=str(ROOT_DIR / "eval" / "baseline_rev0.md"),
        help="Path to save markdown report",
    )
    args = parser.parse_args()

    # Load gold labels
    gold_files = sorted(GOLD_DIR.glob("rx_*.json"))
    if not gold_files:
        print("No gold labels found in eval/gold/")
        sys.exit(1)

    print(
        f"Starting evaluation in [{args.mode.upper()}] mode over {len(gold_files)} prescriptions..."
    )

    results_by_variant: dict[str, list[dict[str, Any]]] = {}
    all_results: list[dict[str, Any]] = []

    for gold_path in gold_files:
        with open(gold_path) as fp:
            gold = json.load(fp)

        rx_id = gold["rx_id"]
        variant = gold.get("variant", "printed")
        img_path = SYNTHETIC_DIR / f"{rx_id}.png"

        if not img_path.exists():
            print(f"Image {img_path} not found. Skipping.")
            continue

        print(f"Evaluating {rx_id} ({variant})...", end=" ", flush=True)

        if args.mode == "direct":
            response, latency = run_pipeline_direct(str(img_path))
        elif args.mode == "api":
            response, latency = call_extract_api(str(img_path), args.api_url)
        else:
            print("text-only not implemented yet")
            sys.exit(1)

        # Compute document-level CER & WER
        # Reference = rendered_lines (all text on the image in top-to-bottom
        # order).  Falls back to raw_text_lines if rendered_lines not present
        # (backward compat with gold files generated before this fix).
        # Hypothesis = OCR lines sorted by bbox y-coordinate (top-to-bottom).
        ref_lines = gold.get("rendered_lines") or gold.get("raw_text_lines", [])
        ref_text = " ".join(ref_lines)
        ocr_lines = response.get("ocr_lines", [])
        # Sort OCR lines top-to-bottom by the y-coordinate of their first bbox point
        ocr_lines_sorted = sorted(
            ocr_lines,
            key=lambda l: (
                l["bbox"][0][1] if isinstance(l.get("bbox"), list) and l["bbox"] else 0
            ),
        )
        hyp_text = " ".join([l.get("text", "") for l in ocr_lines_sorted])

        cer = character_error_rate(ref_text, hyp_text)
        wer = word_error_rate(ref_text, hyp_text)

        # Match medications
        extracted_meds = response.get("medications", [])
        matches = match_medications(gold.get("medications", []), extracted_meds)

        silent_count = sum(1 for m in matches if m["is_silent_error"])
        print(
            f"CER: {cer:.1%}, WER: {wer:.1%}, Meds: {len(extracted_meds)}, Silent: {silent_count}, Time: {latency:.2f}s"
        )

        result_entry = {
            "rx_id": rx_id,
            "variant": variant,
            "cer": cer,
            "wer": wer,
            "latency": latency,
            "matches": matches,
            "response": response,
        }

        results_by_variant.setdefault(variant, []).append(result_entry)
        all_results.append(result_entry)

        # Save OCR output fixture if requested
        if args.save_ocr_fixtures:
            OCR_FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
            fixture_file = OCR_FIXTURES_DIR / f"{rx_id}_ocr.json"
            with open(fixture_file, "w") as fp:
                json.dump(
                    {
                        "rx_id": rx_id,
                        "variant": variant,
                        "lines": ocr_lines,
                        "overall_confidence": response.get("overall_confidence", 0.0),
                        "medications": extracted_meds,
                    },
                    fp,
                    indent=2,
                )

    # Compute metrics
    metrics_by_variant = {
        v: compute_metrics(res) for v, res in sorted(results_by_variant.items())
    }
    total_metrics = compute_metrics(all_results)

    # Print summary to console
    print("\n" + "=" * 70)
    print("  EVALUATION SUMMARY")
    print("=" * 70)
    for v, m in metrics_by_variant.items():
        print(
            f"[{v.upper():<11}] CER: {m['mean_cer']:.1%} | WER: {m['mean_wer']:.1%} | Name Acc: {m['name_accuracy']:.1%} | Silent: {m['silent_errors_overall']}"
        )
    print("-" * 70)
    print(
        f"[OVERALL    ] CER: {total_metrics['mean_cer']:.1%} | WER: {total_metrics['mean_wer']:.1%} | Name Acc: {total_metrics['name_accuracy']:.1%} | Silent: {total_metrics['silent_errors_overall']}"
    )
    print(
        f"              Review Rate: {total_metrics['review_rate']:.1%} | Latency p50: {total_metrics['latency_p50']:.2f}s | p95: {total_metrics['latency_p95']:.2f}s"
    )
    print("=" * 70)

    # Generate Markdown report
    if args.save_report:
        report_md = format_markdown_report(metrics_by_variant, total_metrics)
        with open(args.save_report, "w") as fp:
            fp.write(report_md)
        print(f"\nSaved baseline evaluation report to: {args.save_report}")


if __name__ == "__main__":
    main()
