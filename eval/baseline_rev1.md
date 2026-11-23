# MediScript-AI v2 — Baseline Evaluation Report (Rev 1: Post-Diagnostic)

> **Measurement Date:** 2026-11-23  
> **Pipeline Mode:** Direct In-Process (`EasyOCREngine` + Heuristic Extraction + `parse_dosage`)  
> **Legacy Gemini Fallback:** Disabled (`USE_LEGACY_GEMINI=false`, verified)  
> **Evaluation Phase:** Phase 0.5 (Harness Diagnostic & Measurement Fixes)  

---

## 1. Executive Summary: Before vs. After (Rev 0 vs. Rev 1)

In Phase 0.5, we audited the evaluation harness and pipeline wiring to resolve implausible Rev 0 baseline metrics (Printed CER 142.7%, Dosage Accuracy 0.0%). No OCR preprocessing filters or threshold tuning were applied; all improvements stem from correcting evaluation reference alignment, OCR line ordering, and dosage field matching.

| Metric | Rev 0 (Before) | Rev 1 (After) | Delta | Explanation of Fix |
|---|---|---|---|---|
| **Printed CER** | 142.7% | **3.7%** | **-139.0%** | Replaced med-lines-only reference with full `rendered_lines` + sorted OCR lines by bbox y-coordinate + case/whitespace normalization. |
| **Printed WER** | 123.9% | **14.6%** | **-109.3%** | Reference strings now align 1-to-1 with visual reading order. |
| **Noisy CER** | 144.2% | **10.2%** | **-134.0%** | Full rendered reference eliminates character inflation from headers/footers. |
| **Noisy WER** | 133.3% | **17.9%** | **-115.4%** | Normalized tokenization and sorting eliminate out-of-order word penalties. |
| **Handwritten CER** | 119.4% | **16.3%** | **-103.1%** | Same reference correction; shows true EasyOCR degradation on cursive fonts. |
| **Handwritten WER** | 138.9% | **64.1%** | **-74.8%** | Reflects realistic word error rate on cursive handwriting without fine-tuning. |
| **Overall CER** | 135.5% | **9.0%** | **-126.5%** | Corrected document-level OCR accuracy across all 25 prescriptions. |
| **Overall WER** | 130.6% | **31.1%** | **-99.5%** | Document-level WER across all 25 prescriptions. |
| **Dosage Accuracy** | 0.0% | **25.8%** | **+25.8%** | Fixed 2-line window in extraction + normalized comparison to dosage shorthand tokens (`1-0-1`, `BD`, etc.). |
| **Brand Name Accuracy** | 31.3% | **33.9%** | **+2.6%** | Improved line ordering ensures fewer brand tokens are misassigned. |
| **Generic Name Accuracy** | 28.2% | **29.8%** | **+1.6%** | Slight improvement from brand name extraction stability; still bottlenecked by 10-row mapping table. |
| **Review Rate** | 65.6% | **20.2%** | **-45.4%** | Review rate now reflects actual confidence scores rather than false mismatches. |
| **Latency (p50 / p95)** | 1.11s / 1.23s | **1.11s / 1.32s** | ±0.0s | Unchanged; direct in-process execution with zero network overhead. |

---

## 2. OCR Accuracy Breakdown by Variant (Rev 1)

| Variant | Samples | Mean CER | Mean WER | Status vs Target |
|---|---|---|---|---|
| **Printed** | 12 | **3.7%** | **14.6%** | ✅ Far exceeds target (Target: ≤ 10.0% CER) |
| **Noisy** | 5 | **10.2%** | **17.9%** | ⚠️ Close to target (Target: ≤ 10.0% CER) |
| **Handwritten** | 8 | **16.3%** | **64.1%** | ℹ️ Expected baseline for cursive (Target: Phase 1 preprocessing) |
| **Overall** | 25 | **9.0%** | **31.1%** | ✅ Clean baseline established |

> [!NOTE]
> **Printed CER is 3.7%**, well under the ~20% diagnostic threshold. EasyOCR is performing as expected on clean text; the earlier 142.7% metric was entirely an evaluation harness bug where a 4-line gold reference was compared against a 15-line OCR hypothesis.

---

## 3. Field-Level Extraction Accuracy (Rev 1)

| Field | Measured Accuracy | Target (Phase 2) | Gap Analysis |
|---|---|---|---|
| **Brand Name** | 33.9% | ≥ 75.0% | `en_core_web_sm` lacks biomedical entity recognition; missed brands default to noun chunks. |
| **Generic Name** | 29.8% | ≥ 70.0% | `brand_mapping.csv` contains only 10 rows. Phase 2 will integrate the 250k-row Indian A-Z dataset. |
| **Strength** | 5.6% | ≥ 75.0% | Current heuristic regex only captures single tokens ending in `mg`/`ml`; misses composite strengths (e.g. `400mg+600mg`). |
| **Dosage Schedule** | 25.8% | ≥ 90.0% | Restored from 0.0% via 2-line sliding window. Remaining failures are due to handwritten token distortion (`SOS` → `IOOF`). |

---

## 4. Safety Metrics & Silent Error Audit

| Metric | Measured Rate | Target | Verdict |
|---|---|---|---|
| **Overall Silent Error Rate** | 79.8% (99 errors) | 0.0% (0 known) | 🔴 Requires Phase 2 NER upgrade & Phase 4 safety gating |
| └─ Brand Name Silent Error | 52.4% | 0.0% | Misclassified brand names with confidence ≥ 0.6 |
| └─ Generic Name Silent Error | 32.3% | 0.0% | Unmapped generics passing review threshold |
| └─ Strength Silent Error | 57.3% | 0.0% | Incomplete strength extraction passing review |
| └─ Dosage Silent Error | 31.5% | 0.0% | Fallback dosages passing review |
| **Review Rate (Flagged Items)** | 20.2% | ≤ 40.0% on printed | ✅ Well within ceiling |

> [!IMPORTANT]
> The elevated silent error rate (79.8%) is now an **accurate reflection of model state**, not a harness bug:
> 1. In Rev 0, silent errors were masked or corrupted by incorrect dosage field comparisons.
> 2. With extraction evaluating against true gold values, the weakness of the baseline heuristic parser (`en_core_web_sm`) is exposed: when OCR confidence is high (~0.85) on a printed line, but spaCy misidentifies the drug name, `combined_conf` stays > 0.6 and the item is **not** flagged for review.
> 3. This establishes the exact clinical safety baseline that Phase 2 (`scispaCy` / `en_ner_bc5cdr_md`) and Phase 4 (safety layer verification) must drive down to 0.0%.

---

## 5. Summary of Phase 0.5 Fixes Applied

1. **`scripts/generate_test_prescriptions.py`**:
   - Added `rendered_lines` to gold JSON output: captures all text rendered onto the image in top-to-bottom reading order (doctor header, patient details, date, diagnosis, Rx symbol, medications, notes, signature).
2. **`scripts/eval_pipeline.py`**:
   - Switched CER/WER reference to `gold["rendered_lines"]`.
   - Added top-to-bottom bounding box sorting (`bbox[0][1]`) for OCR hypothesis lines.
   - Implemented `_normalize_text_for_cer`: lowercase + collapsed whitespace applied symmetrically to both reference and hypothesis.
   - Created `extract_dosage_shorthand` to normalize comparisons between gold shorthand (`BD`, `1-0-1`) and extracted dosage lines.
3. **`services/extraction/app/main.py`**:
   - Implemented top-to-bottom OCR line sorting before processing.
   - Added 2-line sliding window: when a medication line (FORM + Drug) is detected at index $N$, line $N+1$ is evaluated for dosage schedule patterns and associated with the medication entity.
4. **`scripts/tests/test_eval_metrics.py`**:
   - Added 43 unit tests verifying CER/WER against `jiwer`, validating reference improvement, testing brand normalization, and checking dosage shorthand extraction. All 43 pass.
