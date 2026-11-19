# MediScript-AI v2 — Implementation Plan (Rev 2)

> **Student project constraints:** All tooling is free/open-source unless a cost is explicitly flagged.
> Medical-safety and privacy risks are marked 🔴 (critical) or 🟠 (important).
>
> **Scope cut:** This plan defines a **v2.0 MVP** (Phases 0–5 + minimal frontend).
> Redis caching, Hindi i18n, the WCAG accessibility audit, and production deployment
> are deferred to v2.1+.

---

## Table of Contents

1. [Current State Baseline](#0--current-state-baseline)
2. [Phase 0 — Evaluation Infrastructure & Gold Set](#phase-0--evaluation-infrastructure--gold-set)
3. [Phase 1 — Vision Service (OCR + Preprocessing)](#phase-1--vision-service-ocr--preprocessing)
4. [Phase 2 — Extraction Service (NER + Dosage Normalizer)](#phase-2--extraction-service-ner--dosage-normalizer)
5. [Phase 3 — RAG Service (Vector Store + Corpus)](#phase-3--rag-service-vector-store--corpus)
6. [Phase 4 — Safety Layer](#phase-4--safety-layer)
7. [Phase 5 — Gateway Orchestration & Error Handling](#phase-5--gateway-orchestration--error-handling)
8. [Phase 6 — Frontend (MVP)](#phase-6--frontend-mvp)
9. [Phase 7 — CI/CD & Demo Deployment](#phase-7--cicd--demo-deployment)
10. [v2.1 Backlog (Post-MVP)](#v21-backlog-post-mvp)
11. [Timeline Summary](#timeline-summary)
12. [Open Questions & Assumptions](#open-questions--assumptions)

---

## 0 — Current State Baseline

### What exists

| Component | File(s) | State |
|-----------|---------|-------|
| **Gateway** | `services/backend-api/app/main.py` | Working, but defaults `USE_LEGACY_GEMINI=true` — real pipeline is wired but disabled |
| **Vision** | `services/vision/app/main.py` + `engine.py` | Structurally complete; `EasyOCREngine` and `GoogleVisionEngine` implemented; preprocessor (OpenCV resize, grayscale, denoise) in place |
| **Extraction** | `services/extraction/app/main.py` + `dosage_normalizer.py` | spaCy + EntityRuler wired; dosage normalizer handles 1-0-1, OD, BD, TDS, QID, HS, SOS, PRN, STAT; brand_mapping.csv is a stub (10 rows) |
| **RAG** | `services/rag/app/main.py` + `vector_store.py` | FAISS and Qdrant backends implemented; corpus NOT seeded; index is in-memory only (lost on restart) |
| **Safety** | `services/backend-api/app/safety/classifier.py` | 3-tier (Explain → Inform → Guide), allergy + drug-drug + drug-condition checks; interactions.yaml has only 3 entries |
| **Schemas** | `schemas/prescription.py`, `schemas/rag.py`, `schemas/raw_text.py` | Rich Pydantic v2 models defined but NOT yet used by the microservices (each service uses its own inline models) |
| **Frontend** | `frontend/` | Next.js 16 + React 19 + Tailwind 4 + Zustand; scan page, results page, landing page — **already migrated from Streamlit** |
| **Corpus ingest** | `scripts/ingest_corpus.py` | Fetches from openFDA and POSTs to `/ingest`; not wired into startup or build |
| **CI** | `.github/workflows/ci.yml` | Lint (ruff) + schema tests only; no service-level tests |

### Critical gaps (blockers before v2 goes live)

1. `USE_LEGACY_GEMINI` defaults to `true` — pipeline never runs in production
2. FAISS index is **in-memory only** — restarts lose all knowledge
3. `brand_mapping.csv` has 10 rows; useless for real prescriptions
4. spaCy model `en_core_web_sm` is a general English model — no medical vocabulary
5. Safety `interactions.yaml` has 3 interactions; real-world has thousands
6. RAG corpus is never seeded automatically
7. No authentication on the backend API — any client can call `/api/v1/extract`
8. CORS set to `allow_origins=["*"]` — exposes PHI to any browser origin
9. No rate limiting on the extraction endpoint
10. **No test set** — no way to measure any accuracy claim
11. `gemini-3.6-flash` model name in `.env.example` doesn't exist (should be `gemini-2.0-flash`)

---

## Phase 0 — Evaluation Infrastructure & Gold Set

> **Why this is first:** Every later phase's "definition of done" depends on measuring
> accuracy against a labeled test set. Without Phase 0, those criteria are unmeasurable.

**Goal:** Build a labeled gold set, an eval script, and a rough end-to-end skeleton so every subsequent phase is measured against real numbers from day one.

### Tasks

| # | Task | Detail |
|---|------|--------|
| 0.1 | **Collect/synthesize 20–30 test prescriptions** | Generate synthetic prescription images with known ground truth (see generator below). Mix: 15 printed, 10 handwritten-style, 5 noisy/skewed. Never use real patient data. |
| 0.2 | **Create gold-label annotations** | JSON file per image: medications (name, generic, strength, dosage), diagnoses, notes — human-verified ground truth |
| 0.3 | **Write eval script (`scripts/eval_pipeline.py`)** | Runs each image through the full pipeline, compares output to gold labels, computes metrics |
| 0.4 | **Define key metrics** | CER (jiwer), WER (jiwer), field-level exact match, **silent error rate** (wrong-and-confident: incorrect extraction where `needs_review=false`), end-to-end latency |
| 0.5 | **Wire rough end-to-end skeleton** | Flip `USE_LEGACY_GEMINI=false` in a test docker-compose override so the pipeline runs (even if results are bad). This gives every later phase a real measurable baseline. |
| 0.6 | **Store test assets safely** | `eval/fixtures/` with synthetic images + `eval/gold/` with label JSON. Add `eval/fixtures/real/` to `.gitignore` for any real (never committed) samples. |

### Synthetic Prescription Generator

```python
# scripts/generate_test_prescriptions.py
# Uses Pillow to render prescriptions with known text onto templates.
# Handwritten-style: use a handwriting font (e.g., Caveat from Google Fonts).
# Add noise/skew variants with OpenCV augmentations.
# Output: image + ground-truth JSON (one file per prescription).
```

### The Silent Error Rate — The Key Safety Metric

> 🔴 **The dangerous case is not a wrong extraction — it's a wrong extraction shown
> without a flag.** `needs_review=false` on an incorrect drug name or dosage is the
> worst possible outcome. This metric must be tracked from Phase 0 onward.

```
silent_error_rate = (wrong_extractions_where_needs_review_is_false) / total_extractions
```

**Target: silent error rate = 0% on the gold set.** Any non-zero value is a release blocker.

### Files / Services Touched

- `scripts/generate_test_prescriptions.py` — new
- `scripts/eval_pipeline.py` — new (extend existing `eval/run_eval.py`)
- `eval/fixtures/` — synthetic images
- `eval/gold/` — label JSON files
- `docker-compose.override.yml` — test override with `USE_LEGACY_GEMINI=false`

### Dependencies

None (Phase 0 is standalone and must come first).

### Definition of Done

- [ ] 20+ synthetic prescription images generated with ground-truth JSON
- [ ] Eval script runs end-to-end and prints: CER, WER, field accuracy, silent error rate, latency
- [ ] Baseline numbers recorded (they will be bad — that's the point)
- [ ] Silent error rate metric is defined and tracked

---

## Phase 1 — Vision Service (OCR + Preprocessing)

**Goal:** Produce reliable line-level text with bounding boxes and per-line confidence from prescription images.

### Tasks

| # | Task | Detail |
|---|------|--------|
| 1.1 | **Keep EasyOCR as default** | Free, offline, no cloud dependency. Google Vision is opt-in via `OCR_ENGINE=google`. |
| 1.2 | **A/B test preprocessing steps** | Do NOT assume all steps help. EasyOCR (deep-learning based) often does better on grayscale or colour than on binarized/thresholded images. Test each step against the gold set and keep only those that reduce CER. |
| 1.3 | **Conservative preprocessing pipeline** | Start with: resize cap (already done) + grayscale (already done) + deskew (Hough). Add CLAHE and adaptive thresholding ONLY if A/B test shows CER improvement. |
| 1.4 | **PDF multi-page support** | Currently only reads page 0; loop over all pages and concatenate lines |
| 1.5 | **EasyOCR model caching** | Bake model files into Docker image to avoid download at runtime |
| 1.6 | **Add `/health/ready` endpoint** | Returns 503 until OCR engine is loaded |

### Tech Choices

| Choice | Justification |
|--------|---------------|
| **EasyOCR (default)** | Free, Python-native, handles printed text well, no cloud dependency |
| **Google Cloud Vision (opt-in)** | Better accuracy; costs ~$1.50/1000 images 💰 — upgrade path, not default |
| **Tesseract** | Rejected — worse than EasyOCR on handwritten text; needs system-level install |

### Handwriting Reality Check

> 🟠 **Doctors' handwriting is an unsolved problem.** EasyOCR and even Google Vision
> struggle badly with cursive medical handwriting. Expect 30–50%+ WER on handwritten
> prescriptions. Do NOT set unrealistic targets.
>
> **Strategy:** Flag all low-confidence lines (`< 0.6`) with `needs_review=true`.
> The user must be able to manually correct OCR output. The safety net is the
> human-in-the-loop, not the OCR engine.

### Dependencies

Phase 0 (gold set needed to measure CER/WER improvements).

### Risks

| Risk | Mitigation |
|------|-----------|
| 🔴 Low OCR accuracy on handwritten Rx → wrong drug names | `needs_review=true` when confidence < 0.6; never silently pass low-confidence extractions |
| 🟠 Preprocessing hurts deep-learning OCR | A/B test each step; only keep steps that measurably reduce CER |
| 🟠 EasyOCR first-load is 10–30s | Pre-load at startup; `/health/ready` returns 503 until ready |

### Definition of Done

- [ ] CER ≤ 10% on printed prescriptions in the gold set (measured with jiwer)
- [ ] Preprocessing changes measurably improve CER vs. raw EasyOCR (A/B tested)
- [ ] Multi-page PDF returns lines from all pages
- [ ] Every OCR line with confidence < 0.6 is flagged `needs_review=true`
- [ ] `/health/ready` returns 200 only after model loaded
- [ ] Silent error rate remains 0% (wrong text without review flag)

---

## Phase 2 — Extraction Service (NER + Dosage Normalizer)

**Goal:** Turn raw OCR lines into structured medication objects with generic names, normalized dosage, and confidence scores.

### Tasks

| # | Task | Detail |
|---|------|--------|
| 2.1 | **Upgrade spaCy model** | Switch to `en_ner_bc5cdr_md` (scispaCy) — this gives **CHEMICAL** and **DISEASE** entity labels. The generic `en_core_sci_sm` outputs a single undifferentiated `ENTITY` label and cannot distinguish drugs from diseases. |
| 2.2 | **Install scispaCy correctly** | scispaCy models install from a URL, not plain pip. Pin in Dockerfile: `pip install https://s3-us-west-2.amazonaws.com/ai2-s3-scispacy/releases/v0.5.4/en_ner_bc5cdr_md-0.5.4.tar.gz` |
| 2.3 | **Expand brand_mapping.csv** | Use the **A-Z Medicine Dataset of India** (Kaggle, free) + **India's National List of Essential Medicines (NLEM)** (government publication, free). Do NOT scrape CIMS — it's proprietary. Target ≥ 500 brand→generic mappings. |
| 2.4 | **Improve dosage normalizer** | Add: half-tablet fractions (½, 1/2), QHS, weekly (OW), fortnight (Q2W), Q4H/Q6H/Q8H, INJ IM/IV, gtt (drops) |
| 2.5 | **Strength regex** | Extract strength reliably (500mg, 1g, 1000IU, 250mg/5ml) |
| 2.6 | **Diagnosis extraction** | Use `en_ner_bc5cdr_md` DISEASE entities + keyword heuristics (c/o, k/c/o, dx:, diagnosis:) |
| 2.7 | **Align with canonical schemas** | Use `schemas/prescription.py` `MedicationItem` as the response model |

### Tech Choices

| Choice | Justification |
|--------|---------------|
| **scispaCy `en_ner_bc5cdr_md`** | Free; trained on biomedical text; outputs CHEMICAL and DISEASE labels — exactly what we need |
| **~~`en_core_sci_sm`~~** | Rejected — outputs generic `ENTITY` label only; no drug/disease distinction |
| **rapidfuzz** | Already used; fast fuzzy matching for brand name lookup |
| **A-Z Medicine Dataset (Kaggle)** | Free; 11,000+ Indian brand names with generics |
| **India NLEM** | Free government list of essential medicines |
| **~~CIMS India~~** | Rejected — proprietary; scraping violates terms of service and free-only constraint |
| **BioBERT / MedBERT** | Deferred to v3 — requires GPU or slow on CPU |

### Dependencies

Phase 0 (gold set), Phase 1 (OCR line objects).

### Risks

| Risk | Mitigation |
|------|-----------|
| 🔴 Wrong drug name → wrong generic → wrong safety check | Confidence threshold + `needs_review=true`; track silent error rate |
| 🟠 Brand mapping misses → `generic_name = null` | RAG query falls back to raw name; always surface `needs_review=true`; UI shows "no generic mapping found" rather than silently omitting |

### Definition of Done

- [ ] `en_ner_bc5cdr_md` correctly identifies CHEMICAL entities in test prescriptions
- [ ] `brand_mapping.csv` has ≥ 200 rows from Kaggle A-Z dataset + NLEM
- [ ] Dosage normalizer unit tests cover all abbreviation types (10+ cases) + fraction handling
- [ ] `generic_name` populated for ≥ 70% of medications in gold set
- [ ] **Silent error rate = 0%** (no wrong-and-confident drug names)

---

## Phase 3 — RAG Service (Vector Store + Corpus)

**Goal:** Provide grounded, cited drug information from openFDA. No hallucinated answers. Index persists across restarts.

### Tasks

| # | Task | Detail |
|---|------|--------|
| 3.1 | **Persist FAISS index to disk** | Save `faiss_store/index.bin` + `faiss_store/chunks.pkl` to a Docker volume. Load on startup. |
| 3.2 | **Seed corpus at build time** | Run `ingest_corpus.py --limit 500` during Docker image build (or into a mounted volume), NOT at first boot. Otherwise the index is lost with the container. |
| 3.3 | **Expand corpus: openFDA** | Already done; increase to 500 labels. Chunk by section with 128-token overlap. |
| 3.4 | **Expand corpus: WHO EML** | Parse WHO EML PDFs with PyMuPDF. Gives globally relevant essential medicine info. |
| 3.5 | **Embedding model** | Keep `all-MiniLM-L6-v2` for now. Upgrading to `pritamdeka/S-PubMedBert-MS-MARCO` is a v2.1 improvement — it's much larger and slower on CPU. |
| 3.6 | **Calibrate similarity threshold** | The current 0.3 score cutoff is arbitrary and depends on the embedding model. Calibrate on real queries from the gold set: run the top-5 retrieval, check precision at different thresholds, pick the cutoff that maximises precision without losing too many true positives. |

### Dropped from MVP

| Dropped | Reason |
|---------|--------|
| **Redis cache (was 3.7)** | Premature optimization. A 500-chunk FAISS FlatIP lookup is already sub-millisecond. Redis adds another service to run. Defer to v2.1 when corpus grows to 10k+ chunks. |
| **Qdrant production mode** | FAISS is sufficient for MVP. Qdrant is documented as opt-in for production scale. |
| **PubMedBERT embeddings** | Slower on CPU; MiniLM is good enough for 500 chunks. Upgrade when retrieval precision plateaus. |

### Retrieval Strategy

```
query: "paracetamol contraindications"
   │
   ▼
SentenceTransformer.encode(query)       # all-MiniLM-L6-v2
   ▼
FAISS.search(query_emb, k=20)
   ▼
Post-filter by metadata.generic_name
   ▼
Top-5 by cosine score, threshold ≥ CALIBRATED_CUTOFF
   ▼
Return [{text, metadata, score}]
```

### Dependencies

Phase 2 (generic names from extraction are used as filters in RAG queries).

### Risks

| Risk | Mitigation |
|------|-----------|
| 🔴 RAG returns irrelevant chunk → wrong drug info displayed | Calibrated score threshold; always show citation source; only return retrieved text verbatim — never generate new text |
| 🟠 openFDA corpus is US-focused; Indian brand names may not be covered | Supplement with WHO EML; clearly state data source limitations in the UI |

### Definition of Done

- [ ] FAISS index persists across container restarts (Docker volume)
- [ ] ≥ 500 openFDA drug label chunks ingested at build time
- [ ] Retrieval returns relevant chunk for ≥ 80% of test queries (top-5 precision)
- [ ] Similarity threshold calibrated on real queries (not arbitrary 0.3)
- [ ] `/ingest` and `/retrieve` have integration tests with a real FAISS index

---

## Phase 4 — Safety Layer

**Goal:** Classify and surface risk alerts using the 3-tier system. Never suppress; always disclaim. Be honest about data limitations.

### Tasks

| # | Task | Detail |
|---|------|--------|
| 4.1 | **Drug interaction data: DDInter + openFDA** | Do NOT manually curate 50 interactions — that's medical-liability work. Instead: (a) use the `drug_interactions` section already in the openFDA labels ingested in Phase 3, and (b) integrate **DDInter** (free for academic use, 300k+ interactions). Keep the existing `interactions.yaml` as a small high-priority override list. |
| 4.2 | **Pregnancy / age-band checks** | Flag known teratogens (ACE inhibitors, isotretinoin, warfarin, methotrexate, statins) if `pregnancy_flag=true` |
| 4.3 | **Disclaimer enforcement** | Every `inform` and `guide` response must include the medical disclaimer — make it non-optional |
| 4.4 | **False reassurance prevention** | When no alerts are found, the UI must NOT imply safety. Display: "No interactions found in our limited database. This does not mean no interactions exist. Always consult your doctor or pharmacist." |
| 4.5 | **Tier routing unit tests** | Test each of Explain / Inform / Guide paths in isolation |
| 4.6 | **Audit logging** | Log only: timestamp, pipeline_status, confidence scores, alert types (severity + type, NOT drug names). 🔴 Drug names are health data under DPDP Act 2023. Never log full OCR text or image bytes. |

### Classification Tiers

| Tier | Trigger | Response |
|------|---------|---------|
| **Explain** | Dosage shorthand decoded | Plain-language timing (e.g., "1 morning, 1 night after food for 5 days") |
| **Inform** | Drug info retrieved from corpus | Verbatim retrieved text + citation (openFDA / WHO); always with disclaimer |
| **Guide** | Allergy match, drug-drug or drug-condition alert | High-priority alert with severity + message; always "Discuss with your doctor or pharmacist" |

### 🔴 Medical Safety Rules (non-negotiable)

1. **Never generate new medical text** — Inform tier surfaces retrieved corpus text verbatim only.
2. **Never suppress an alert** — Even low-severity drug-drug interactions must be shown.
3. **Always include disclaimer** — Every API response with medical content must include `medical_disclaimer`.
4. **Low-confidence extractions must be flagged** — `needs_review: true` surfaced clearly in UI.
5. **No dosage advice** — System explains *what is prescribed*, never advises *whether to take it*.
6. **"No alerts" ≠ "safe"** — Absence of alerts must be accompanied by a database-limitation notice.
7. **Audit logs must not contain PHI** — Log metadata only (timestamps, severity, pipeline_status).

### Dependencies

Phase 2 (generic names), Phase 3 (RAG context for drug_interactions and contraindications).

### Risks

| Risk | Mitigation |
|------|-----------|
| 🔴 Missing drug interaction → false reassurance | Rule 6: always state database limitations. Use DDInter (300k+ interactions) rather than manual curation. |
| 🔴 RAG text misidentified as matching another drug | Require word-boundary match + `len(other_med) > 4` check (already present) |
| 🟠 DDInter license is academic-only | Verify license terms; if non-commercial use only, document this restriction |

### Definition of Done

- [ ] DDInter data integrated or openFDA `drug_interactions` sections indexed and queried
- [ ] Pregnancy flags tested against 5 known teratogens
- [ ] Every API response with medications includes `medical_disclaimer`
- [ ] "No interactions found" message includes database-limitation notice
- [ ] Audit logs contain no drug names, OCR text, or image bytes
- [ ] Safety tier unit tests: ≥ 10 tests per tier

---

## Phase 5 — Gateway Orchestration & Error Handling

**Goal:** Harden the Backend-API: flip the pipeline default, add auth, rate limiting, and handle the Gemini fallback privacy issue.

### Tasks

| # | Task | Detail |
|---|------|--------|
| 5.1 | **Set `USE_LEGACY_GEMINI=false`** | Flip the default; Gemini path becomes the opt-in fallback |
| 5.2 | **Auth via Next.js API route** | Do NOT put an API key in the browser-facing frontend — anyone can read it from DevTools. Instead: frontend calls `POST /api/extract` on the Next.js server, which forwards to the backend with the secret key. The secret never leaves the server. |
| 5.3 | **Rate limiting** | Use `slowapi` (free) on `/api/v1/extract`: 10 req/min per IP |
| 5.4 | **Fix CORS** | Restrict `allow_origins` to the frontend's actual domain |
| 5.5 | **Graceful fallbacks** | If Vision service fails → return `pipeline_status.vision = "failed"` with error details; never return a 500 without detail |
| 5.6 | **Request ID tracing** | Add `X-Request-ID` header; propagate through all service calls |
| 5.7 | **File size / MIME enforcement in gateway** | Enforce ≤ 10MB, `image/jpeg`, `image/png`, `application/pdf` server-side (client-side already does this) |
| 5.8 | **Gemini fallback: explicit user consent** | 🔴 Sending prescription images to the Gemini API means sending PHI to Google. This requires: (a) explicit user opt-in in the UI ("Send to Google AI for analysis?"), (b) checking your Gemini API tier's data handling policy, (c) documenting this in the privacy policy. Default: OFF. |

### Auth Flow (Revised)

```
Browser → POST /api/extract (Next.js API route, no auth header needed)
   │
   └─ Next.js server → POST backend:8000/api/v1/extract
                        with X-API-Key: SECRET (from server env)
```

The user never sees or holds the API key. Session auth (JWT/cookies) is a v2.1 improvement.

### Dependencies

Phases 1–4 all complete before pipeline default is flipped.

### Risks

| Risk | Mitigation |
|------|-----------|
| 🔴 Gemini fallback sends PHI to Google without consent | Default OFF; require explicit UI opt-in; document in privacy policy |
| 🟠 Vision cold-start (EasyOCR load) causes timeout | Gateway timeout is 20s; Vision has 15s start_period in healthcheck; `/health/ready` guards readiness |

### Definition of Done

- [ ] `USE_LEGACY_GEMINI=false` in `docker-compose.yml`
- [ ] Auth routed through Next.js server route — no API key in browser
- [ ] Rate limiting tested: 11th request returns 429
- [ ] CORS tested: cross-origin request from non-allowed origin rejected
- [ ] Gemini fallback requires explicit user opt-in
- [ ] Integration test: full pipeline end-to-end with a gold set prescription image

---

## Phase 6 — Frontend (MVP)

**Goal:** Surface pipeline output correctly and add the human-in-the-loop editing step — the real safety net.

> The frontend is **already Next.js 16 + React 19 + Tailwind 4**. No migration needed.
> Focus on connecting the new pipeline output and adding the editable results step.

### Tasks

| # | Task | Detail |
|---|------|--------|
| 6.1 | **Display `pipeline_status`** | Badges: Vision ✓ / Extraction ✓ / RAG ✓ / Legacy ⚠ |
| 6.2 | **Safety alert cards** | Render `safety.alerts` with severity colour-coding (HIGH=red, CAUTION=amber, INFO=blue) |
| 6.3 | **`needs_review` indicator** | Highlight medications with `needs_review: true` prominently with a yellow/amber banner |
| 6.4 | **Human-in-the-loop editing** | 🔴 Users must be able to **edit and confirm** extracted fields (drug name, dosage, strength). This is the real safety net. Display extracted fields as editable form inputs, with a "Confirm" button. |
| 6.5 | **Explain tier UI** | Render `safety.explain` text as a friendly dosage card (DosageDots component already exists) |
| 6.6 | **Citations** | Show `safety.inform.citations` as source links |
| 6.7 | **Database limitation notice** | When no alerts are found, display: "No interactions found in our limited database. Always consult your doctor." |
| 6.8 | **Gemini fallback consent UI** | If `GEMINI_FALLBACK=true` is enabled, show a clear opt-in dialog before sending the image to Google |
| 6.9 | **Proxy API route** | `frontend/src/app/api/extract/route.ts` — server-side proxy to backend with secret key |

### Dropped from MVP

| Dropped | Reason |
|---------|--------|
| **Hindi i18n (was 6.7)** | next-intl is installed but Hindi NER doesn't exist yet. Defer to v2.1. |
| **WCAG accessibility audit (was 6.8)** | Important but not MVP-blocking. Defer to v2.1. |
| **User profile form** | Nice-to-have. Defer to v2.1 with user accounts. |

### Dependencies

Phase 5 (stable API contract).

### Definition of Done

- [ ] Safety alerts displayed for a known drug-drug interaction (test with gold set)
- [ ] `needs_review` flag visible in UI with editable fields
- [ ] Users can edit and confirm extracted medications
- [ ] Database limitation notice shown when no alerts found
- [ ] Pipeline status badges rendered correctly
- [ ] Vitest coverage ≥ 70% for new components

---

## Phase 7 — CI/CD & Demo Deployment

**Goal:** Automated tests, robust CI pipeline, and a working demo deployment.

### Testing Strategy

| Layer | Framework | Coverage Target |
|-------|-----------|-----------------|
| Unit: dosage normalizer | pytest | 100% of abbreviation cases |
| Unit: safety classifier tiers | pytest | ≥ 80% |
| Unit: vector store ingest/retrieve | pytest | ≥ 70% |
| Integration: service-to-service | pytest + testcontainers | Vision → Extraction → RAG happy path |
| E2E: browser | Playwright (already in frontend) | Scan page upload → results page |
| Eval: pipeline accuracy | eval_pipeline.py | CER, WER, field accuracy, **silent error rate** |

### Expanded CI Jobs

```yaml
jobs:
  lint-python           # ruff check + format (exists)
  test-schemas          # schema unit tests (exists)
  test-extraction       # dosage normalizer + NER
  test-safety           # safety classifier
  test-rag              # ingest + retrieve
  eval-pipeline         # run eval script, assert silent_error_rate == 0
  lint-frontend         # eslint
  test-frontend         # vitest
  build-docker          # build all 4 service images
```

> Vision service tests are expensive (EasyOCR model loading). Run them manually or in a
> weekly cron job, not on every PR.

### Demo Deployment

| Option | RAM | Cost | Notes |
|--------|-----|------|-------|
| **Hugging Face Spaces (CPU)** | ~16GB | Free | Best free option for a demo. Enough RAM for EasyOCR + spaCy + FAISS. Supports Docker. |
| **Self-hosted VPS (Hetzner)** | 4GB+ | ~€4/mo | Most control; cheapest paid option |
| **Railway / Render** | — | Verify! | Old free tiers may be discontinued. Check current pricing before committing. |
| **GCP Cloud Run** | — | Free tier (2M req/mo) | EasyOCR model in container adds 30s+ cold start |

> ⚠️ **Fly.io and Railway have changed their free tiers.** Verify current pricing before
> relying on them. The earlier plan recommended Fly.io (256MB) but that can't run EasyOCR.
>
> **Recommendation:** Use **Hugging Face Spaces** (free CPU tier, ~16GB RAM) for a demo
> deployment. It's the only free option with enough RAM to run EasyOCR + spaCy + FAISS
> simultaneously.

### Startup Time Reality Check

> ⚠️ "Start in 60s" is unrealistic. EasyOCR model loading (~15s) + scispaCy model loading
> (~5s) + SentenceTransformer loading (~5s) + FAISS index loading = likely 30–60s just for
> model initialization, before the first request can be served. Document this, set
> appropriate health check `start_period` values, and use the `/health/ready` endpoint.

### 🔴 Privacy & Security Checklist Before Any Public Deployment

- [ ] No real prescription images in git history
- [ ] `.env` never committed (enforced by `.gitignore` ✓)
- [ ] `CORS allow_origins` restricted to frontend domain
- [ ] Auth routed through Next.js server route (no API key in browser)
- [ ] Rate limiting enabled
- [ ] Prescription images deleted from server memory after processing (never persisted)
- [ ] Gemini fallback requires explicit user opt-in (not default)
- [ ] Audit logs contain no PHI (no drug names, OCR text, or image bytes)
- [ ] Privacy policy page reflects actual data handling (placeholder exists in frontend)
- [ ] Terms page reflects actual data handling (placeholder exists in frontend)
- [ ] DPDP Act 2023 (India) compliance reviewed before any public URL is shared
- [ ] "No interactions found" message includes database-limitation notice

### Definition of Done

- [ ] All CI jobs green on `main` branch
- [ ] `docker compose up --build` starts all services (document actual startup time)
- [ ] README quick-start verified on a clean environment
- [ ] Privacy checklist above fully completed before any public URL is shared
- [ ] Demo accessible on Hugging Face Spaces (or equivalent)

---

## v2.1 Backlog (Post-MVP)

These items are explicitly deferred from the MVP to keep scope realistic:

| Item | Original Phase | Reason Deferred |
|------|----------------|-----------------|
| Redis query cache | 3.7 | Premature; FAISS lookup is already fast at 500 chunks |
| PubMedBERT embeddings | 3.6 | Slower on CPU; MiniLM is sufficient for MVP corpus size |
| Hindi i18n | 6.7 | next-intl installed, but Hindi NER doesn't exist |
| WCAG accessibility audit | 6.8 | Important but not MVP-blocking |
| User accounts + prescription history | — | Postgres infrastructure exists; auth is placeholder |
| User profile form (allergies, conditions) | 6.6 | Needs accounts system first |
| ICD-10 code lookup | — | Schema has the field; no data source wired |
| Qdrant production mode | 3.7 | FAISS is sufficient for MVP |
| Fine-tuned BioBERT/MedBERT for NER | 2.x | Requires GPU; v3 upgrade |
| Handwriting fine-tuning (TrOCR) | 1.x | Major ML effort; v3 |

---

## Timeline Summary

> Assumes ~10–15 hours/week (student pace). **MVP = Phases 0–7.**
> Total: ~8 weeks = ~80–120 hours.

| Week | Phase | Focus |
|------|-------|-------|
| 1 | Phase 0 | Gold set, eval script, baseline numbers |
| 2 | Phase 1 | Vision: A/B test preprocessing, model caching, multi-page PDF |
| 3–4 | Phase 2 | Extraction: `en_ner_bc5cdr_md`, Kaggle brand data, dosage fractions |
| 5 | Phase 3 | RAG: FAISS persistence, build-time corpus seeding, threshold calibration |
| 6 | Phase 4 | Safety: DDInter/openFDA interactions, disclaimers, false reassurance fix |
| 7 | Phase 5+6 | Gateway hardening + frontend MVP (editable results, safety cards) |
| 8 | Phase 7 | CI expansion, demo deployment, privacy checklist |

**Critical path:** 0 → 1 → 2 → 3 → 4 → 5 (must be sequential). Phases 6 and 7 can overlap with 5.

---

## Open Questions & Assumptions

| # | Topic | Detail | Status |
|---|-------|--------|--------|
| A1 | Language scope | English + Latin Rx abbreviations only. Hindi Rx deferred to v2.1. | Decided |
| A2 | NER model | `en_ner_bc5cdr_md` (CHEMICAL + DISEASE labels), not `en_core_sci_sm` (generic ENTITY only). | Decided |
| A3 | Brand data source | Kaggle A-Z Medicine Dataset + India NLEM. NOT CIMS (proprietary). | Decided |
| A4 | Vector store | FAISS default (no extra container). Qdrant deferred to v2.1. | Decided |
| A5 | Corpus seeding | At Docker build time (or mounted volume), not at first boot. | Decided |
| A6 | Auth | Next.js server route proxy (no API key in browser). JWT/sessions deferred to v2.1. | Decided |
| A7 | Gemini fallback | Requires explicit user opt-in (PHI sent to Google). Default OFF. | Decided |
| A8 | Audit logs | Metadata only — no drug names or OCR text (DPDP Act 2023 compliance). | Decided |
| A9 | Gold standard | Human-annotated labels are the gold standard, not Gemini. Gemini is a "baseline". | Decided |
| Q1 | DDInter license | Is DDInter's academic-use license compatible with this project? | Open |
| Q2 | Image storage | Should prescription images be stored (with consent) for model improvement? Currently no — deleted after processing. | Open |
| Q3 | ICD-10 codes | `DiagnosisItem.icd10_code` is in the schema but never populated. Pursue in v2.1? | Open |
| Q4 | Deployment platform | Is Hugging Face Spaces CPU tier sufficient? Need to test with all models loaded. | Open |
| Q5 | `.env.example` model name | `gemini-3.6-flash` doesn't exist. Should be `gemini-2.0-flash`. | Bug — fix immediately |
