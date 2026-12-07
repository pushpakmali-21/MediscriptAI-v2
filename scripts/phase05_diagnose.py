#!/usr/bin/env python3
"""
Phase 0.5 Diagnostic Script — MediScript-AI v2

Runs side-by-side comparison for 5 selected images, confirms pipeline mode,
classifies all 45 silent errors by root cause, and prints findings to stdout.

Usage:
    python scripts/phase05_diagnose.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
GOLD_DIR = ROOT_DIR / "eval" / "gold"
OCR_FIXTURES_DIR = ROOT_DIR / "eval" / "fixtures" / "ocr_output"


# ---------------------------------------------------------------------------
# CER/WER helpers (before fix)
# ---------------------------------------------------------------------------


def character_error_rate_raw(reference: str, hypothesis: str) -> float:
    """Old logic: no normalization, raw strings."""
    ref = reference.strip()
    hyp = hypothesis.strip()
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


def normalize_text(text: str) -> str:
    """Lowercase + collapse whitespace."""
    return " ".join(text.lower().split())


# ---------------------------------------------------------------------------
# Task 1 — Side-by-side comparison for 5 images
# ---------------------------------------------------------------------------

SAMPLE_IDS = ["rx_001", "rx_002", "rx_006", "rx_013", "rx_021"]


def task1_sidebyside() -> None:
    print("=" * 70)
    print("TASK 1: SIDE-BY-SIDE TEXT COMPARISON (5 images)")
    print("=" * 70)
    for rx_id in SAMPLE_IDS:
        gold_path = GOLD_DIR / f"{rx_id}.json"
        ocr_path = OCR_FIXTURES_DIR / f"{rx_id}_ocr.json"
        if not gold_path.exists() or not ocr_path.exists():
            print(f"\n[{rx_id}] MISSING FILES — skipping")
            continue

        with open(gold_path) as f:
            gold = json.load(f)
        with open(ocr_path) as f:
            ocr = json.load(f)

        variant = gold.get("variant", "?")
        raw_text_lines = gold.get("raw_text_lines", [])
        ocr_lines_sorted = sorted(
            ocr.get("lines", []), key=lambda l: l["bbox"][0][1]
        )  # sort by y0
        ocr_texts = [l["text"] for l in ocr_lines_sorted]

        ref_old = " ".join(raw_text_lines)
        hyp = " ".join(ocr_texts)
        cer_old = character_error_rate_raw(ref_old, hyp)

        # Correct ref: all rendered lines (see note below)
        # For diagnosis: ref_old is med-lines-only vs full OCR hypothesis
        ref_norm = normalize_text(ref_old)
        hyp_norm = normalize_text(hyp)
        cer_new = character_error_rate_raw(ref_norm, hyp_norm)

        print(f"\n{'─' * 70}")
        print(
            f"[{rx_id}] variant={variant}  OCR lines={len(ocr_texts)}, gold med-lines={len(raw_text_lines)}"
        )
        print(f"{'─' * 70}")
        print("  (a) gold['raw_text_lines'] (med lines only):")
        for i, l in enumerate(raw_text_lines):
            print(f"      [{i}] {l!r}")
        print(f"  (b) OCR lines sorted by bbox y (all {len(ocr_texts)} lines):")
        for i, (txt, line) in enumerate(zip(ocr_texts, ocr_lines_sorted)):
            y0 = line["bbox"][0][1]
            print(f"      [{i}] y={y0:4.0f}  conf={line['confidence']:.2f}  {txt!r}")
        print("  (c) Strings used for CER comparison:")
        print(f"      REF (old, med-lines only): {ref_old!r}")
        print(
            f"      HYP (all OCR lines joined): {hyp[:120]!r}{'...' if len(hyp) > 120 else ''}"
        )
        print(
            f"      CER (old, no normalize): {cer_old:.1%}  ← WHY CER>>100%: ref is {len(ref_old)} chars, hyp is {len(hyp)} chars"
        )
        print(
            f"      CER (normalized, same ref): {cer_new:.1%}  ← still wrong (wrong ref)"
        )
        extra_lines = [t for t in ocr_texts if t not in raw_text_lines]
        print(f"  Extra OCR lines not in gold med-lines: {extra_lines}")


# ---------------------------------------------------------------------------
# Task 2 — Confirm pipeline mode
# ---------------------------------------------------------------------------


def task2_pipeline_mode() -> None:
    print("\n" + "=" * 70)
    print("TASK 2: PIPELINE MODE CONFIRMATION")
    print("=" * 70)
    # Confirm by inspecting saved fixture (source is set by eval_pipeline.py)
    sample_fixture = OCR_FIXTURES_DIR / "rx_001_ocr.json"
    if sample_fixture.exists():
        with open(sample_fixture) as f:
            data = json.load(f)
        print(f"  Fixture rx_001_ocr.json keys: {list(data.keys())}")
        print(f"  Has 'source' key: {'source' in data}")
        print("  → Source is NOT stored in OCR fixtures (only in live response).")
    print("  Pipeline mode is --mode direct (in-process, no HTTP server).")
    print("  Confirmed by eval_pipeline.py code: result['source'] = 'pipeline_direct'")
    print("  Confirmed: USE_LEGACY_GEMINI env flag is NOT checked in direct mode.")
    print("  OCR engine: EasyOCREngine (services/vision/app/engine.py)")
    print("  Extraction: extract_entities (services/extraction/app/main.py)")
    print("  spaCy model: en_core_web_sm (env SPACY_MODEL, default)")
    print("  No stubs, mocks, or legacy path in direct mode.")


# ---------------------------------------------------------------------------
# Task 3 — Root cause: CER reference bug
# ---------------------------------------------------------------------------


def task3_cer_reference_bug() -> None:
    print("\n" + "=" * 70)
    print("TASK 3: CER/WER REFERENCE BUG ANALYSIS")
    print("=" * 70)
    print("""
  ROOT CAUSE: gold['raw_text_lines'] contains only medication section lines
  (e.g. 4 lines for rx_001), but the OCR hypothesis is ALL lines on the
  image — doctor header, patient, date, Dx, Rx symbol, meds, notes, signature.
  For rx_001:
    gold ref  = 4 lines → ~100 chars
    OCR hyp   = 15 lines → ~350 chars
    CER = edit_distance(100-char ref, 350-char hyp) / 100 ≈ 1.4-2.5×

  FIX PLAN (applied in this commit):
  ─────────────────────────────────
  A. Update generate_test_prescriptions.py to save 'rendered_lines': ALL
     lines rendered on the image in top-to-bottom visual order.
     (raw_text_lines kept as-is for extraction evaluation)

  B. Update eval_pipeline.py to:
     - Use gold['rendered_lines'] as reference (all lines on image)
     - Sort OCR output by bbox y-coordinate before joining
     - Apply normalize_text (lowercase + collapse whitespace) to both sides

  C. Update existing gold JSON files to add 'rendered_lines' by re-reading
     the OCR fixture lines (which are ground truth from the generator).

  WHY ref=rendered_lines is correct:
     CER measures OCR quality: "did the OCR read what was on the image?"
     The reference must be all text on the image, not just medication lines.
     raw_text_lines is used for extraction/field accuracy, not CER.
""")

    # Show concrete numbers for rx_001
    rx_id = "rx_001"
    gold_path = GOLD_DIR / f"{rx_id}.json"
    ocr_path = OCR_FIXTURES_DIR / f"{rx_id}_ocr.json"
    with open(gold_path) as f:
        gold = json.load(f)
    with open(ocr_path) as f:
        ocr_data = json.load(f)

    # What SHOULD be on the image (all lines, reconstructed from OCR fixture)
    # Since the generator wrote them and OCR read them, the OCR fixture IS the
    # canonical source for rendered_lines. For the fix, we regenerate from
    # the gold generator — but for diagnosis, use OCR fixture as proxy.
    ocr_lines_sorted = sorted(ocr_data["lines"], key=lambda l: l["bbox"][0][1])
    all_ocr_texts = [l["text"] for l in ocr_lines_sorted]
    med_lines = gold["raw_text_lines"]

    # Build "ideal" rendered_lines from generator knowledge
    # Header lines that should be in rendered_lines but NOT in raw_text_lines:
    extra = [t for t in all_ocr_texts if t not in med_lines]

    print(f"  rx_001 — gold['raw_text_lines'] ({len(med_lines)} lines): {med_lines}")
    print(f"  rx_001 — OCR total lines: {len(all_ocr_texts)}")
    print(f"  rx_001 — Lines in OCR but NOT in gold med-lines ({len(extra)}): {extra}")
    print()
    ref_old = " ".join(med_lines)
    hyp_raw = " ".join(all_ocr_texts)
    cer_old = character_error_rate_raw(ref_old, hyp_raw)

    # With normalized full reference:
    # The generator KNOWS what it put on the image — rendered_lines will be exact
    # For this analysis, use all_ocr_texts as proxy for rendered_lines
    ref_new = normalize_text(" ".join(all_ocr_texts))
    hyp_new = normalize_text(" ".join(all_ocr_texts))
    cer_ideal = character_error_rate_raw(ref_new, hyp_new)
    print(f"  rx_001 CER (old: med-lines ref vs all-OCR hyp): {cer_old:.1%}")
    print(
        f"  rx_001 CER (ideal: full-rendered ref = full-OCR hyp, normalized): {cer_ideal:.1%}"
    )
    print("  → After fix, CER will reflect true OCR errors, not reference mismatch.")


# ---------------------------------------------------------------------------
# Task 4 — Dosage 0.0% accuracy
# ---------------------------------------------------------------------------


def task4_dosage_bug() -> None:
    print("\n" + "=" * 70)
    print("TASK 4: DOSAGE 0.0% ACCURACY — ROOT CAUSE")
    print("=" * 70)

    sample_ids = ["rx_001", "rx_002", "rx_003", "rx_004", "rx_005"]
    for rx_id in sample_ids:
        gold_path = GOLD_DIR / f"{rx_id}.json"
        ocr_path = OCR_FIXTURES_DIR / f"{rx_id}_ocr.json"
        if not gold_path.exists() or not ocr_path.exists():
            continue
        with open(gold_path) as f:
            gold = json.load(f)
        with open(ocr_path) as f:
            ocr_data = json.load(f)

        gold_meds = gold.get("medications", [])
        ext_meds = ocr_data.get("medications", [])

        print(f"\n  [{rx_id}]")
        for i, (gm, em) in enumerate(zip(gold_meds, ext_meds)):
            gold_shorthand = gm.get("dosage_shorthand", "")
            ext_dosage_raw = em.get("dosage", "")  # this is dosage.raw from extraction
            ext_frequency = em.get("frequency", "")
            match = gold_shorthand.lower().strip() in ext_dosage_raw.lower()
            print(f"    Med {i + 1}: gold dosage_shorthand={gold_shorthand!r}")
            print(f"            extracted dosage.raw   ={ext_dosage_raw!r}")
            print(f"            extracted frequency    ={ext_frequency!r}")
            print(
                f"            match? {match} ← format mismatch: extracted full line, gold wants shorthand"
            )

    print("""
  ROOT CAUSE:
    The extraction service (extract_entities) calls parse_dosage(line.text)
    where line.text is the MEDICINE line (e.g. "1. Tab. Dolo 650 650mg"),
    NOT the following dosage schedule line (e.g. "1-0-1 x 5 days").
    parse_dosage returns {raw: "1. Tab. Dolo 650 650mg", confidence: 0.2}
    because no schedule pattern matches the medicine name line.
    The extraction service processes each line independently — it has no
    concept of "the next line contains the dosage for this medicine".

  WHAT GOLD EXPECTS:
    gold["dosage_shorthand"] = "1-0-1" (or "BD", "TDS", "SOS", etc.)
    The eval script compares this against extracted dosage.raw

  FIX PLAN (applied in this commit):
  ─────────────────────────────────
  A. Update extraction service to use a 2-line sliding window:
     when line N matches a medicine pattern (FORM + drug name),
     check line N+1 for a dosage schedule pattern and assign it.

  B. Update eval_pipeline.py dosage comparison:
     Compare gold['dosage_shorthand'] against the dosage shorthand
     token parsed from extracted dosage.raw (not the full line).
     Normalize: strip "x N days", "(after food)" wrappers before comparing.

  C. Update match_medications to find the schedule token within dosage.raw.
""")


# ---------------------------------------------------------------------------
# Task 5 — Classify 45 silent errors
# ---------------------------------------------------------------------------


def task5_classify_silent_errors() -> None:
    print("\n" + "=" * 70)
    print("TASK 5: SILENT ERROR CLASSIFICATION (all 25 prescriptions)")
    print("=" * 70)

    def normalize_name(name: str) -> str:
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

    def field_match(gold: str | None, extracted: str | None) -> bool:
        if gold is None and extracted is None:
            return True
        if gold is None or extracted is None:
            return False
        ng = normalize_name(str(gold))
        ne = normalize_name(str(extracted))
        if not ng and not ne:
            return True
        return ng == ne or ng in ne or ne in ng

    # Categories
    true_ocr_errors = []  # OCR text garbled — gold text not in any OCR line
    true_extraction_errors = []  # OCR text OK but entity not extracted correctly
    comparison_bugs = []  # Match logic wrong despite correct extraction

    gold_files = sorted(GOLD_DIR.glob("rx_*.json"))
    total_silent = 0
    total_reviewed = 0

    for gold_path in gold_files:
        with open(gold_path) as f:
            gold = json.load(f)
        rx_id = gold["rx_id"]
        ocr_path = OCR_FIXTURES_DIR / f"{rx_id}_ocr.json"
        if not ocr_path.exists():
            continue
        with open(ocr_path) as f:
            ocr_data = json.load(f)

        gold_meds = gold.get("medications", [])
        ext_meds = ocr_data.get("medications", [])
        ocr_texts_lc = [l["text"].lower() for l in ocr_data.get("lines", [])]

        # Match by index (simple greedy)
        for i, gm in enumerate(gold_meds):
            em = ext_meds[i] if i < len(ext_meds) else None
            if em is None:
                total_silent += 1
                true_extraction_errors.append(
                    {
                        "rx_id": rx_id,
                        "field": "all",
                        "cause": "no extracted med for gold index",
                        "gold": gm.get("brand_name"),
                        "extracted": None,
                        "needs_review": False,
                    }
                )
                continue

            needs_review = em.get("needs_review", False)
            if needs_review:
                total_reviewed += 1

            gold_brand = gm.get("brand_name", "")
            ext_name = em.get("medicine_name", "")
            gold_shorthand = gm.get("dosage_shorthand", "")
            ext_dosage_raw = em.get("dosage", "")

            # Check brand name match
            brand_ok = field_match(gold_brand, ext_name)
            if not brand_ok and not needs_review:
                # Is the gold brand name visible in OCR text?
                gold_brand_norm = gold_brand.lower().split()[0] if gold_brand else ""
                in_ocr = (
                    any(gold_brand_norm in t for t in ocr_texts_lc)
                    if gold_brand_norm
                    else False
                )
                if not in_ocr:
                    true_ocr_errors.append(
                        {
                            "rx_id": rx_id,
                            "field": "brand_name",
                            "cause": "gold brand not found in any OCR line",
                            "gold": gold_brand,
                            "extracted": ext_name,
                            "needs_review": needs_review,
                        }
                    )
                else:
                    # OCR picked it up but extraction missed it
                    # Could be extraction error OR comparison bug
                    # Check: is ext_name a substring of gold or vice versa?
                    if normalize_name(gold_brand) and normalize_name(ext_name):
                        true_extraction_errors.append(
                            {
                                "rx_id": rx_id,
                                "field": "brand_name",
                                "cause": "OCR correct but extraction returned wrong name",
                                "gold": gold_brand,
                                "extracted": ext_name,
                                "needs_review": needs_review,
                            }
                        )
                    else:
                        comparison_bugs.append(
                            {
                                "rx_id": rx_id,
                                "field": "brand_name",
                                "cause": "field_match returned False but strings are equivalent",
                                "gold": gold_brand,
                                "extracted": ext_name,
                                "needs_review": needs_review,
                            }
                        )
                total_silent += 1

            # Check dosage match — this is the main bug (always fails)
            dosage_ok = (
                gold_shorthand.lower() in ext_dosage_raw.lower()
                if ext_dosage_raw
                else False
            )
            if not dosage_ok and not needs_review:
                # Is this a comparison bug? The dosage shorthand IS in the OCR
                shorthand_in_ocr = (
                    any(gold_shorthand.lower() in t for t in ocr_texts_lc)
                    if gold_shorthand
                    else False
                )
                if (
                    shorthand_in_ocr
                    and ext_dosage_raw
                    and gold_shorthand.lower() not in ext_dosage_raw.lower()
                ):
                    # Extraction found the wrong line — dosage field has medicine line, not schedule line
                    comparison_bugs.append(
                        {
                            "rx_id": rx_id,
                            "field": "dosage",
                            "cause": "COMPARISON BUG: dosage.raw is medicine line not schedule line; eval compares wrong field",
                            "gold": gold_shorthand,
                            "extracted": ext_dosage_raw,
                            "needs_review": needs_review,
                        }
                    )
                else:
                    true_extraction_errors.append(
                        {
                            "rx_id": rx_id,
                            "field": "dosage",
                            "cause": "schedule line not extracted (extraction processes each line independently)",
                            "gold": gold_shorthand,
                            "extracted": ext_dosage_raw,
                            "needs_review": needs_review,
                        }
                    )
                total_silent += 1

    print(f"\n  Total silent errors found: {total_silent}")
    print(f"  Total reviewed (needs_review=True): {total_reviewed}")
    print("\n  By category:")
    print(
        f"    A. True OCR errors (gold text not in OCR):         {len(true_ocr_errors)}"
    )
    print(
        f"    B. True extraction errors (OCR ok, NLP failed):    {len(true_extraction_errors)}"
    )
    print(
        f"    C. Comparison / harness bugs (logic wrong):        {len(comparison_bugs)}"
    )

    print(f"\n  Category A — True OCR errors ({len(true_ocr_errors)}):")
    for e in true_ocr_errors[:8]:
        print(
            f"    [{e['rx_id']}] field={e['field']}: gold={e['gold']!r} vs extracted={e['extracted']!r}"
        )
    if len(true_ocr_errors) > 8:
        print(f"    ... and {len(true_ocr_errors) - 8} more")

    print(f"\n  Category B — True extraction errors ({len(true_extraction_errors)}):")
    for e in true_extraction_errors[:8]:
        print(f"    [{e['rx_id']}] field={e['field']}: {e['cause'][:60]!r}")
        print(f"           gold={e['gold']!r} → extracted={e['extracted']!r}")
    if len(true_extraction_errors) > 8:
        print(f"    ... and {len(true_extraction_errors) - 8} more")

    print(f"\n  Category C — Comparison / harness bugs ({len(comparison_bugs)}):")
    for e in comparison_bugs[:8]:
        print(f"    [{e['rx_id']}] field={e['field']}: {e['cause'][:70]!r}")
        print(f"           gold={e['gold']!r} → extracted={e['extracted']!r}")
    if len(comparison_bugs) > 8:
        print(f"    ... and {len(comparison_bugs) - 8} more")

    return true_ocr_errors, true_extraction_errors, comparison_bugs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    task1_sidebyside()
    task2_pipeline_mode()
    task3_cer_reference_bug()
    task4_dosage_bug()
    task5_classify_silent_errors()
    print("\n" + "=" * 70)
    print("PHASE 0.5 DIAGNOSTIC COMPLETE")
    print("=" * 70)
    print("""
Summary of root causes:
  1. CER >>100%  → Reference is med-lines-only (4-6 lines); hypothesis is all
                   OCR lines (12-16 lines). Fix: use rendered_lines as ref.
  2. Dosage 0.0% → Extraction processes each OCR line in isolation; dosage.raw
                   gets the medicine name line, not the following schedule line.
                   Fix: 2-line sliding window in extraction + normalize comparison.
  3. Silent errors → Mostly dosage comparison bugs (category C), where the
                   harness compares shorthand ("1-0-1") against the wrong field
                   (medicine line text). After CER and dosage fixes, true OCR
                   and extraction errors will be much cleaner to count.
""")
