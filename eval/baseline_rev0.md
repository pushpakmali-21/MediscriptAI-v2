# MediScript-AI v2 — Baseline Evaluation Report (Rev 0)

> **Measurement Date:** 2026-11-23  
> **Pipeline Mode:** Direct In-Process (Vision + Heuristic NER + Dosage Normalizer)  
> **Legacy Gemini Fallback:** Disabled (`USE_LEGACY_GEMINI=false`)  

---

## 1. OCR Accuracy by Variant (CER & WER)

| Variant | Samples | Mean CER | Mean WER | Notes |
|---|---|---|---|---|
| **Handwritten** | 8 | 119.4% | 138.9% | Baseline before preprocessing tuning |
| **Noisy** | 5 | 144.2% | 133.3% | Baseline before preprocessing tuning |
| **Printed** | 12 | 142.7% | 123.9% | Baseline before preprocessing tuning |
| **Overall** | 25 | **135.5%** | **130.6%** | Full 25-prescription test suite |

---

## 2. Field-Level Extraction Accuracy

| Field | Overall Accuracy | Target (Phase 2) | Status |
|---|---|---|---|
| **Brand Name** | 31.3% | ≥ 75.0% | ⚠️ Under target |
| **Generic Name** | 28.2% | ≥ 70.0% | ⚠️ Under target (10-row stub) |
| **Strength** | 29.0% | ≥ 75.0% | ⚠️ Under target |
| **Dosage Schedule** | 0.0% | ≥ 90.0% | ⚠️ Under target |

---

## 3. Safety Metrics (Silent Error Rate & Review Rate)

| Metric | Measured Rate | Target | Verdict |
|---|---|---|---|
| **Overall Silent Error Rate** | 34.4% (45 errors) | 0.0% (0 known) | 🔴 Needs gating |
| └─ Brand Name Silent Error | 34.4% | 0.0% | Unflagged incorrect/missing brand |
| └─ Generic Name Silent Error | 29.0% | 0.0% | Unflagged missing generic mapping |
| └─ Strength Silent Error | 29.0% | 0.0% | Unflagged strength mismatch |
| └─ Dosage Silent Error | 29.0% | 0.0% | Unflagged schedule mismatch |
| **Review Rate (Flagged Items)** | 65.6% | ≤ 40.0% on printed | ⚠️ High review rate |

---

## 4. Latency Benchmarks

- **p50 Latency:** 1.11s per prescription (CPU)
- **p95 Latency:** 1.23s per prescription (CPU)

## 5. Key Baseline Takeaways
1. **Generic Name Mapping is the bottleneck:** `brand_mapping.csv` has only 10 rows, leading to high generic mismatch rates.
2. **Handwritten vs Printed degradation:** EasyOCR demonstrates significantly higher WER on cursive handwritten scripts, confirming that `needs_review` gating is strictly necessary.
3. **Dosage Normalizer succeeds on clean tokens:** Standard `1-0-1` and `OD` patterns extract well when OCR tokens are undamaged, but degrade when digits are OCR-confused (e.g. `O` vs `0`).