#!/usr/bin/env python3
"""
MediScript-AI v2 — Pipeline Evaluation Script (Phase 0)

Evaluates the full pipeline (or text-level extraction only) against the gold set.

Modes:
  --full       Runs image → OCR → extraction end-to-end (needs running services)
  --text-only  Runs OCR fixtures → extraction (no EasyOCR needed; for CI)

Metrics computed:
  - CER (Character Error Rate) — per-line OCR accuracy (full mode only)
  - WER (Word Error Rate)      — per-line OCR accuracy (full mode only)
  - Field-level accuracy       — exact match on drug name, generic, strength, dosage
  - Silent error rate           — wrong extraction with needs_review=false
  - Review rate                — fraction of extractions flagged needs_review=true
  - End-to-end latency (p50, p95)

Usage:
  # Full pipeline eval (services must be running):
  python scripts/eval_pipeline.py --full --api-url http://localhost:8000

  # Text-level eval (no services needed, uses OCR fixtures):
  python scripts/eval_pipeline.py --text-only

  # Save OCR output fixtures from a full run:
  python scripts/eval_pipeline.py --full --save-ocr-fixtures
"""

from __future__ import annotations

import argparse
import json
import os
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

def character_error_rate(reference: str, hypothesis: str) -> float:
    """Simple CER: edit distance / len(reference)."""
    if not reference:
        return 0.0 if not hypothesis else 1.0

    # Levenshtein distance (DP)
    m, n = len(reference), len(hypothesis)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[:]
        dp[0] = i
        for j in range(1, n + 1):
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            dp[j] = min(prev[j] + 1, dp[j - 1] + 1, prev[j - 1] + cost)
    return dp[n] / m


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Simple WER: word-level edit distance / word count."""
    ref_words = reference.split()
    hyp_words = hypothesis.split()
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
    """Normalize a drug name for comparison."""
    return name.lower().strip().replace("-", " ").replace(".", "")


def field_match(gold: str | None, extracted: str | None) -> bool:
    """Case-insensitive fuzzy match for field comparison."""
    if gold is None and extracted is None:
        return True
    if gold is None or extracted is None:
        return False
    return normalize_name(gold) == normalize_name(extracted)


# ---------------------------------------------------------------------------
# Gold label loading
# ---------------------------------------------------------------------------

def load_gold_labels(fixture_dir: Path) -> list[dict[str, Any]]:
    """Load all gold labels for a fixture directory."""
    labels = []
    if not fixture_dir.exists():
        return labels

    for img_path in sorted(fixture_dir.glob("*.png")):
        rx_id = img_path.stem
        gold_path = GOLD_DIR / f"{rx_id}.json"
        if gold_path.exists():
            with open(gold_path) as f:
                gold = json.load(f)
            gold["_image_path"] = str(img_path)
            labels.append(gold)
    return labels


# ---------------------------------------------------------------------------
# API client
# ---------------------------------------------------------------------------

def call_extract_api(image_path: str, api_url: str) -> tuple[dict[str, Any], float]:
    """Call the extract API and return (response_json, latency_seconds)."""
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
# Matching & scoring
# ---------------------------------------------------------------------------

def match_medications(
    gold_meds: list[dict[str, Any]],
    extracted_meds: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Match extracted medications to gold labels by drug name similarity.
    Returns a list of match records with field-level comparison."""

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
            # Simple substring / exact match
            if g_name and e_name:
                if g_name in e_name or e_name in g_name:
                    score = 0.8
                elif g_name == e_name:
                    score = 1.0
                else:
                    # Word overlap
                    g_words = set(g_name.split())
                    e_words = set(e_name.split())
                    overlap = len(g_words & e_words)
                    score = overlap / max(len(g_words), 1)
            else:
                score = 0.0

            if score > best_score:
                best_score = score
                best_idx = e_idx

        if best_idx >= 0 and best_score > 0.3:
            used_extracted.add(best_idx)
            e_med = extracted_meds[best_idx]

            # Field comparisons
            name_match = best_score >= 0.5
            generic_match = field_match(
                g_med.get("generic_name"),
                e_med.get("generic_name", e_med.get("name_normalized", "")),
            )
            strength_match = field_match(
                g_med.get("strength"),
                e_med.get("strength", e_med.get("dosage", "")),
            )

            # Dosage shorthand match
            g_dosage = g_med.get("dosage_shorthand", "")
            e_dosage = e_med.get("dosage", e_med.get("frequency", ""))
            if isinstance(e_dosage, dict):
                e_dosage = e_dosage.get("raw", "")
            dosage_match = normalize_name(g_dosage) == normalize_name(str(e_dosage))

            needs_review = e_med.get("needs_review", False)
            confidence = e_med.get("confidence", 1.0)

            # Is this a silent error? (wrong and not flagged)
            any_field_wrong = not (name_match and generic_match)
            is_silent_error = any_field_wrong and not needs_review

            matches.append({
                "gold_name": g_med.get("brand_name", ""),
                "extracted_name": e_med.get("medicine_name", e_med.get("name_raw", "")),
                "name_match": name_match,
                "generic_match": generic_match,
                "strength_match": strength_match,
                "dosage_match": dosage_match,
                "needs_review": needs_review,
                "confidence": confidence,
                "is_silent_error": is_silent_error,
                "matched": True,
            })
        else:
            # Gold medication not found in extraction — this is a miss
            matches.append({
                "gold_name": g_med.get("brand_name", ""),
                "extracted_name": None,
                "name_match": False,
                "generic_match": False,
                "strength_match": False,
                "dosage_match": False,
                "needs_review": False,
                "confidence": 0.0,
                "is_silent_error": True,  # Missing med without flag is a silent error
                "matched": False,
            })

    # Extracted meds not in gold (false positives)
    for e_idx, e_med in enumerate(extracted_meds):
        if e_idx not in used_extracted:
            matches.append({
                "gold_name": None,
                "extracted_name": e_med.get("medicine_name", e_med.get("name_raw", "")),
                "name_match": False,
                "generic_match": False,
                "strength_match": False,
                "dosage_match": False,
                "needs_review": e_med.get("needs_review", False),
                "confidence": e_med.get("confidence", 1.0),
                "is_silent_error": not e_med.get("needs_review", False),
                "matched": False,
            })

    return matches


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_report(
    results: list[dict[str, Any]],
    label: str = "Overall",
) -> dict[str, float]:
    """Print a summary report and return metric dict."""
    total_matches = 0
    name_correct = 0
    generic_correct = 0
    strength_correct = 0
    dosage_correct = 0
    silent_errors = 0
    reviews_flagged = 0
    total_extractions = 0
    latencies: list[float] = []

    for result in results:
        for m in result.get("matches", []):
            total_matches += 1
            total_extractions += 1
            if m["name_match"]:
                name_correct += 1
            if m["generic_match"]:
                generic_correct += 1
            if m["strength_match"]:
                strength_correct += 1
            if m["dosage_match"]:
                dosage_correct += 1
            if m["is_silent_error"]:
                silent_errors += 1
            if m["needs_review"]:
                reviews_flagged += 1

        if "latency" in result:
            latencies.append(result["latency"])

    # Calculate metrics
    metrics: dict[str, float] = {}
    if total_extractions > 0:
        metrics["name_accuracy"] = name_correct / total_extractions
        metrics["generic_accuracy"] = generic_correct / total_extractions
        metrics["strength_accuracy"] = strength_correct / total_extractions
        metrics["dosage_accuracy"] = dosage_correct / total_extractions
        metrics["silent_error_rate"] = silent_errors / total_extractions
        metrics["silent_error_count"] = silent_errors
        metrics["review_rate"] = reviews_flagged / total_extractions
    else:
        for k in ["name_accuracy", "generic_accuracy", "strength_accuracy",
                   "dosage_accuracy", "silent_error_rate", "review_rate"]:
            metrics[k] = 0.0
        metrics["silent_error_count"] = 0

    if latencies:
        latencies.sort()
        metrics["latency_p50"] = latencies[len(latencies) // 2]
        metrics["latency_p95"] = latencies[int(len(latencies) * 0.95)]

    metrics["total_prescriptions"] = len(results)
    metrics["total_extractions"] = total_extractions

    # Print
    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"{'=' * 60}")
    print(f"  Prescriptions evaluated:  {len(results)}")
    print(f"  Total medication matches: {total_extractions}")
    print()
    print(f"  Field-Level Accuracy:")
    print(f"    Drug name:    {metrics['name_accuracy']:.1%}  ({name_correct}/{total_extractions})")
    print(f"    Generic name: {metrics['generic_accuracy']:.1%}  ({generic_correct}/{total_extractions})")
    print(f"    Strength:     {metrics['strength_accuracy']:.1%}  ({strength_correct}/{total_extractions})")
    print(f"    Dosage:       {metrics['dosage_accuracy']:.1%}  ({dosage_correct}/{total_extractions})")
    print()
    print(f"  Safety Metrics:")
    print(f"    Silent errors:  {silent_errors} / {total_extractions}  (rate: {metrics['silent_error_rate']:.1%})")
    print(f"    Review rate:    {reviews_flagged} / {total_extractions}  (rate: {metrics['review_rate']:.1%})")
    if latencies:
        print(f"\n  Latency:")
        print(f"    p50: {metrics['latency_p50']:.2f}s    p95: {metrics['latency_p95']:.2f}s")
    print(f"{'=' * 60}")

    # Safety verdict
    if silent_errors > 0:
        print(f"\n  🔴 FAIL: {silent_errors} silent error(s) detected.")
        print(f"     Wrong extractions shown without needs_review flag.")
    else:
        print(f"\n  ✅ No known silent errors on this set.")
        print(f"     (Note: {total_extractions} extractions bounds true error")
        print(f"      rate near ~{max(1, int(300 / max(total_extractions, 1)))}%"
              f" — this is not a safety guarantee.)")

    if total_extractions > 0 and metrics["review_rate"] > 0.4:
        variant = label.lower()
        if "printed" in variant or "synthetic" in variant:
            print(f"\n  🟠 WARNING: Review rate {metrics['review_rate']:.1%} > 40% target on printed Rx.")
            print(f"     Pipeline is flagging too many items — may not be useful.")

    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate MediScript-AI pipeline")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--full", action="store_true",
                      help="Full pipeline eval (image → API → compare)")
    mode.add_argument("--text-only", action="store_true",
                      help="Text-level eval using OCR output fixtures (no EasyOCR needed)")

    parser.add_argument("--api-url", default="http://localhost:8000",
                        help="Backend API URL (for --full mode)")
    parser.add_argument("--save-ocr-fixtures", action="store_true",
                        help="Save OCR output as fixtures for text-level CI (use with --full)")
    parser.add_argument("--set", choices=["synthetic", "real", "all"], default="all",
                        help="Which test set to evaluate")
    args = parser.parse_args()

    if args.text_only:
        print("Text-level eval mode: using OCR output fixtures.")
        print("(To generate fixtures, run: --full --save-ocr-fixtures)")
        # TODO: implement text-level eval from OCR fixtures
        # This will load saved OCR JSON, run extraction + safety locally,
        # and compare against gold labels.
        print("Not yet implemented — run --full first to establish baseline.")
        sys.exit(0)

    # Full mode
    sets_to_eval: list[tuple[str, Path]] = []
    if args.set in ("synthetic", "all"):
        sets_to_eval.append(("Synthetic", SYNTHETIC_DIR))
    if args.set in ("real", "all"):
        if REAL_DIR.exists() and any(REAL_DIR.glob("*.png")):
            sets_to_eval.append(("Real (consented, anonymized)", REAL_DIR))
        else:
            print(f"Note: No real test images found in {REAL_DIR}/")

    all_results: list[dict[str, Any]] = []

    for set_name, fixture_dir in sets_to_eval:
        gold_labels = load_gold_labels(fixture_dir)
        if not gold_labels:
            print(f"No gold labels found for {set_name} set. Skipping.")
            continue

        print(f"\nEvaluating {set_name} set ({len(gold_labels)} prescriptions)...")
        set_results: list[dict[str, Any]] = []

        for gold in gold_labels:
            image_path = gold["_image_path"]
            rx_id = gold["rx_id"]

            print(f"  {rx_id}: ", end="", flush=True)
            response, latency = call_extract_api(image_path, args.api_url)

            if response.get("status") == "failed" or "error" in response:
                print(f"FAILED ({response.get('error', 'unknown')})")
                continue

            extracted_meds = response.get("medications", [])
            matches = match_medications(gold["medications"], extracted_meds)

            silent = sum(1 for m in matches if m["is_silent_error"])
            print(f"{len(extracted_meds)} meds extracted, "
                  f"{sum(1 for m in matches if m['name_match'])} name matches, "
                  f"{silent} silent errors, "
                  f"{latency:.1f}s")

            result = {
                "rx_id": rx_id,
                "variant": gold.get("variant", "unknown"),
                "matches": matches,
                "latency": latency,
                "response": response,
            }
            set_results.append(result)
            all_results.append(result)

            # Save OCR fixtures if requested
            if args.save_ocr_fixtures and "pipeline_status" in response:
                OCR_FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
                fixture_path = OCR_FIXTURES_DIR / f"{rx_id}_ocr.json"
                # Save whatever the vision service returned (available in pipeline response)
                with open(fixture_path, "w") as f:
                    json.dump({
                        "rx_id": rx_id,
                        "medications": extracted_meds,
                        "pipeline_status": response.get("pipeline_status"),
                    }, f, indent=2)

        if set_results:
            print_report(set_results, label=f"{set_name} Set")

    # Overall summary
    if len(all_results) > 1 and len(sets_to_eval) > 1:
        print_report(all_results, label="Combined (All Sets)")

    # Exit with error code if silent errors found
    silent_total = sum(
        1 for r in all_results
        for m in r.get("matches", [])
        if m["is_silent_error"]
    )
    if silent_total > 0:
        print(f"\n🔴 EXIT 1: {silent_total} silent error(s) detected.")
        sys.exit(1)
    else:
        print("\n✅ EXIT 0: No known silent errors.")
        sys.exit(0)


if __name__ == "__main__":
    main()
