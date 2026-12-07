# MediScript-AI v2 — Implementation Plan (Rev 3)

> **Student project constraints:** All tooling is free/open-source unless a cost is explicitly flagged.
> Medical-safety and privacy risks are marked 🔴 (critical) or 🟠 (important).
>
> **Scope:** This plan defines a **v2.0 MVP** (Phases 0–7, 8 weeks).
> Redis caching, Hindi i18n, the WCAG accessibility audit, PubMedBERT embeddings,
> and user accounts are deferred to v2.1+.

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
| **Schemas** | `schemas/prescription.py`, `schemas/rag.py`, `schemas/raw_text.py` | Rich Pydantic v2 models defined but NOT yet used by the microservices |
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
11. `gemini-3.6-flash` model name in `.env.example` — verify against Google's current model list before trusting any name

---

## Phase 0 — Evaluation Infrastructure & Gold Set

> **Why this is first:** Every later phase's "definition of done" depends on measuring
> accuracy against a labeled test set. Without Phase 0, those criteria are unmeasurable.

**Goal:** Build a labeled gold set, an eval script, and a rough end-to-end skeleton so every subsequent phase is measured against real numbers from day one.

### Tasks

| # | Task | Detail |
|---|------|--------|
| 0.1 | **Synthesize 20–30 test prescriptions** | Generate synthetic prescription images with known ground truth (see generator below). Mix: 15 printed, 10 handwritten-style, 5 noisy/skewed. |
| 0.2 | **Collect 5–10 consented real prescriptions** | Ask friends/family for anonymized real prescriptions (redact patient name/address). Store in `eval/fixtures/real/` (gitignored, never committed). These are the reality check. |
| 0.3 | **Create gold-label annotations** | JSON file per image: medications (name, generic, strength, dosage), diagnoses, notes — human-verified ground truth |
| 0.4 | **Write eval script (`scripts/eval_pipeline.py`)** | Runs each image through the full pipeline, compares output to gold labels, computes all metrics |
| 0.5 | **Define key metrics** | CER (jiwer), WER (jiwer), field-level exact match, **silent error rate**, **review rate**, end-to-end latency |
| 0.6 | **Wire rough end-to-end skeleton** | Flip `USE_LEGACY_GEMINI=false` in a test docker-compose override so the pipeline runs (even if results are bad). This gives every later phase a real measurable baseline. |
| 0.7 | **Store test assets safely** | `eval/fixtures/synthetic/` for generated images. `eval/fixtures/real/` for consented real samples (gitignored). `eval/gold/` for label JSON files. |
| 0.8 | **Write text-level eval fixtures** | Save OCR output snapshots to `eval/fixtures/ocr_output/` so extraction-and-below can be tested on PRs without loading EasyOCR. |

### Synthetic Prescription Generator

```python
# scripts/generate_test_prescriptions.py
# Uses Pillow to render prescriptions with known text onto templates.
# Handwritten-style: use a handwriting font (e.g., Caveat from Google Fonts).
# Add noise/skew variants with OpenCV augmentations.
# Output: image + ground-truth JSON (one file per prescription).
```

> 🟠 **Synthetic ≠ real.** A handwriting font like Caveat is orders of magnitude easier
> than actual doctor handwriting. The synthetic set measures pipeline correctness under
> ideal conditions. The real set (0.2) is the reality check. Report metrics on both
> separately — never conflate them.

### Safety Metrics — Paired Targets

> 🔴 **The dangerous case is a wrong extraction shown without a flag.** But the metric
> can be gamed: flagging everything `needs_review=true` gives 0% silent error rate while
> making the pipeline useless. Both metrics must be tracked together.

```
silent_error_rate = (wrong_extractions_where_needs_review_is_false) / total_extractions
review_rate       = (extractions_where_needs_review_is_true)        / total_extractions
```

**Targets:**
- **Silent error rate:** 0 known silent errors on the gold set.
  (On ~100 extractions this bounds the true rate near ~3%, so it's "no known silent
   errors," not a safety guarantee. Be honest about this.)
- **Review rate:** ≤ 40% on printed prescriptions.
  (If >40% of printed Rx extractions need review, the pipeline is not useful.)
- No review rate target on handwritten prescriptions (expected to be high).

### Files / Services Touched

- `scripts/generate_test_prescriptions.py` — new
- `scripts/eval_pipeline.py` — new (extend existing `eval/run_eval.py`)
- `eval/fixtures/synthetic/` — generated images
- `eval/fixtures/real/` — consented real samples (gitignored)
- `eval/fixtures/ocr_output/` — saved OCR output for text-level CI tests
- `eval/gold/` — label JSON files
- `docker-compose.override.yml` — test override with `USE_LEGACY_GEMINI=false`
- `.gitignore` — add `eval/fixtures/real/`

### Dependencies

None (Phase 0 is standalone and must come first).

### Definition of Done

- [ ] 20+ synthetic prescription images generated with ground-truth JSON
- [ ] 5+ consented real prescriptions collected and anonymized (gitignored)
- [ ] OCR output fixtures saved for text-level eval (no EasyOCR needed in CI)
- [ ] Eval script runs end-to-end and prints: CER, WER, field accuracy, silent error rate, review rate, latency
- [ ] Metrics reported separately for synthetic and real sets
- [ ] Baseline numbers recorded (they will be bad — that's the point)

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
| 1.7 | **Update OCR output fixtures** | After preprocessing changes, re-run OCR on the gold set and update `eval/fixtures/ocr_output/` for downstream CI tests |

### Tech Choices

| Choice | Justification |
|--------|---------------|
| **EasyOCR (default)** | Free, Python-native, handles printed text well, no cloud dependency |
| **Google Cloud Vision (opt-in)** | Better accuracy; costs ~$1.50/1000 images — upgrade path, not default |
| **Tesseract** | Rejected — worse than EasyOCR on handwritten text; needs system-level install |

### Handwriting Reality Check

> 🟠 **Doctors' handwriting is an unsolved problem.** EasyOCR and even Google Vision
> struggle badly with cursive medical handwriting. Expect 30–50%+ WER on real handwritten
> prescriptions. Do NOT set unrealistic targets.
>
> **Strategy:** Flag all low-confidence lines (< 0.6) with `needs_review=true`.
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

- [ ] CER ≤ 10% on printed prescriptions in the synthetic gold set (measured with jiwer)
- [ ] Preprocessing changes measurably improve CER vs. raw EasyOCR (A/B tested)
- [ ] Multi-page PDF returns lines from all pages
- [ ] Every OCR line with confidence < 0.6 is flagged `needs_review=true`
- [ ] `/health/ready` returns 200 only after model loaded
- [ ] Review rate ≤ 40% on printed synthetic prescriptions
- [ ] Silent error rate: 0 known errors on gold set
- [ ] OCR output fixtures updated for downstream text-level CI

---

## Phase 2 — Extraction Service (NER + Dosage Normalizer)

**Goal:** Turn raw OCR lines into structured medication objects with generic names, normalized dosage, and confidence scores.

### Tasks

| # | Task | Detail |
|---|------|--------|
| 2.1 | **Upgrade spaCy model** | Switch to `en_ner_bc5cdr_md` (scispaCy) — this gives **CHEMICAL** and **DISEASE** entity labels. The generic `en_core_sci_sm` outputs a single undifferentiated `ENTITY` label and cannot distinguish drugs from diseases. |
| 2.2 | **Pin scispaCy versions** | Pin `scispacy`, `spacy`, and the model URL together — version mismatches fail at load time. In Dockerfile: `pip install spacy==3.7.6 scispacy==0.5.4` then `pip install https://s3-us-west-2.amazonaws.com/ai2-s3-scispacy/releases/v0.5.4/en_ner_bc5cdr_md-0.5.4.tar.gz` |
| 2.3 | **Expand brand_mapping.csv** | Use the **A-Z Medicine Dataset of India** (Kaggle) + **India's National List of Essential Medicines (NLEM)** (government publication). Verify the Kaggle dataset's license before using — it may have been scraped from a commercial pharmacy site (same concern that got CIMS rejected). Target ≥ 200 brand→generic mappings. |
| 2.4 | **Test EntityRuler + CSV separately from scispaCy** | `en_ner_bc5cdr_md` will NOT recognize Indian brand names like "Dolo" or "Crocin" — that's the EntityRuler and brand_mapping.csv's job. Write separate tests confirming brand name recognition works independently of the NER model. |
| 2.5 | **Improve dosage normalizer** | Add: half-tablet fractions (½, 1/2), QHS, weekly (OW), fortnight (Q2W), Q4H/Q6H/Q8H, INJ IM/IV, gtt (drops) |
| 2.6 | **Strength regex** | Extract strength reliably (500mg, 1g, 1000IU, 250mg/5ml) |
| 2.7 | **Diagnosis extraction** | Use `en_ner_bc5cdr_md` DISEASE entities + keyword heuristics (c/o, k/c/o, dx:, diagnosis:) |
| 2.8 | **Align with canonical schemas** | Use `schemas/prescription.py` `MedicationItem` as the response model |

### Tech Choices

| Choice | Justification |
|--------|---------------|
| **scispaCy `en_ner_bc5cdr_md`** | Free; trained on biomedical text; outputs CHEMICAL and DISEASE labels |
| **~~`en_core_sci_sm`~~** | Rejected — outputs generic `ENTITY` label only; no drug/disease distinction |
| **rapidfuzz** | Already used; fast fuzzy matching for brand name lookup |
| **A-Z Medicine Dataset (Kaggle)** | Free; has Indian brand names with composition columns. **Verify license before use.** |
| **India NLEM** | Free government publication; lists generic names, forms, strengths |
| **~~CIMS India~~** | Rejected — proprietary; scraping violates terms of service |
| **BioBERT / MedBERT** | Deferred to v3 — requires GPU or slow on CPU |

### Dependencies

Phase 0 (gold set + OCR fixtures), Phase 1 (OCR line objects).

### Risks

| Risk | Mitigation |
|------|-----------|
| 🔴 Wrong drug name → wrong generic → wrong safety check | Confidence threshold + `needs_review=true`; track silent error rate |
| 🟠 Brand mapping misses → `generic_name = null` | RAG query falls back to raw name; always surface `needs_review=true`; UI shows "no generic mapping found" rather than silently omitting |
| 🟠 Kaggle dataset license unclear | Check license page; if problematic, fall back to NLEM + manually curated top-100 Indian brands (not medical liability — just brand→generic name pairs) |

### Definition of Done

- [ ] `en_ner_bc5cdr_md` correctly identifies CHEMICAL entities in test prescriptions
- [ ] EntityRuler + brand_mapping.csv recognizes Indian brand names independently (tested separately)
- [ ] spaCy + scispaCy + model versions pinned together (no load failures)
- [ ] `brand_mapping.csv` has ≥ 200 rows (license verified)
- [ ] Dosage normalizer unit tests cover all abbreviation types (10+ cases) + fraction handling
- [ ] `generic_name` populated for ≥ 70% of medications in gold set
- [ ] Review rate ≤ 40% on printed prescriptions
- [ ] Silent error rate: 0 known errors on gold set

---

## Phase 3 — RAG Service (Vector Store + Corpus)

**Goal:** Provide grounded, cited drug information from openFDA. No hallucinated answers. Index persists across restarts.

### Tasks

| # | Task | Detail |
|---|------|--------|
| 3.1 | **Persist FAISS index to disk** | Save `faiss_store/index.bin` + `faiss_store/chunks.pkl` to a Docker volume. Load on startup. |
| 3.2 | **Seed corpus at build time** | Run `ingest_corpus.py --limit 500` during Docker image build (or into a mounted volume), NOT at first boot. Otherwise the index is lost with the container. |
| 3.3 | **Expand corpus: openFDA** | Already done; increase to 500 labels. Chunk by section with 128-token overlap. |
| 3.4 | **Fix FAISS metadata filtering** | FAISS has no native metadata filtering. The current approach (top-20 then post-filter by `generic_name`) can return zero results for the target drug. Fix: maintain a per-drug chunk-ID index (`dict[str, list[int]]`), so retrieval searches only within that drug's chunks. Alternatively, prepend the drug name to the query text to bias the embedding. |
| 3.5 | **Verify embedding normalization** | FAISS `IndexFlatIP` computes inner product, which equals cosine similarity ONLY if vectors are L2-normalized. The code calls `faiss.normalize_L2()` at ingest — confirm it also normalizes at query time (it does). |
| 3.6 | **Calibrate similarity threshold** | The current 0.3 score cutoff is arbitrary and depends on the embedding model. Calibrate on real queries from the gold set: run the top-5 retrieval, check precision at different thresholds, pick the cutoff that maximises precision without losing too many true positives. |
| 3.7 | **Embedding model** | Keep `all-MiniLM-L6-v2` for now. PubMedBERT is a v2.1 improvement — much larger and slower on CPU. |

### Dropped from MVP

| Dropped | Reason |
|---------|--------|
| **Redis cache** | Premature optimization. A 500-chunk FAISS FlatIP lookup is already sub-millisecond. Redis adds another service to run. Defer to v2.1 when corpus grows to 10k+ chunks. |
| **WHO EML chunks** | The WHO EML list mostly contains names, forms and strengths — not contraindication or interaction text. It adds little to the Inform tier. Keep for brand→generic reference but don't ingest as RAG chunks. |
| **Qdrant production mode** | FAISS is sufficient for MVP. |
| **PubMedBERT embeddings** | Slower on CPU; MiniLM is good enough for 500 chunks. |

### Retrieval Strategy (Revised)

```
query: "paracetamol contraindications"
   │
   ▼
SentenceTransformer.encode(query)       # all-MiniLM-L6-v2
   ▼
Lookup chunk IDs for "paracetamol" in per-drug index
   ▼
FAISS.search_subset(query_emb, chunk_ids, k=5)
   OR  FAISS.search(prepended_query_emb, k=10) then filter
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
| 🔴 RAG returns irrelevant chunk → wrong drug info displayed | Per-drug index + calibrated score threshold; always show citation source; only return retrieved text verbatim |
| 🟠 openFDA corpus is US-focused; Indian brand names may not be covered | Clearly state data source limitations in the UI |

### Definition of Done

- [ ] FAISS index persists across container restarts (Docker volume)
- [ ] ≥ 500 openFDA drug label chunks ingested at build time
- [ ] Per-drug filtering returns relevant results (zero-result post-filter bug fixed)
- [ ] Retrieval returns relevant chunk for ≥ 80% of test queries (top-5 precision)
- [ ] Similarity threshold calibrated on real queries (not arbitrary 0.3)
- [ ] Query-time embedding normalization confirmed
- [ ] `/ingest` and `/retrieve` have integration tests

---

## Phase 4 — Safety Layer

**Goal:** Classify and surface risk alerts using the 3-tier system. Never suppress; always disclaim. Be honest about data limitations.

### Tasks

| # | Task | Detail |
|---|------|--------|
| 4.1 | **Drug interaction data: openFDA sections + DDInter** | Use the `drug_interactions` section already in the openFDA labels ingested in Phase 3 as the primary source. Supplement with **DDInter** (free for academic use, 300k+ interactions) if license permits. Keep the existing `interactions.yaml` as a small high-priority override list only. Do NOT manually curate a large interaction list — that's medical-liability work. |
| 4.2 | **Pregnancy / age-band checks via openFDA** | Do NOT hardcode a teratogen list — it goes stale (e.g., statins labeling changed in 2021). Instead, pull from the `pregnancy` and `boxed_warning` sections of the openFDA labels already ingested. Flag any drug whose pregnancy section contains risk language when `pregnancy_flag=true`. |
| 4.3 | **Disclaimer enforcement** | Every `inform` and `guide` response must include the medical disclaimer — make it non-optional |
| 4.4 | **False reassurance prevention** | When no alerts are found, the UI must NOT imply safety. Display: "No interactions found in our limited database. This does not mean no interactions exist. Always consult your doctor or pharmacist." |
| 4.5 | **Tier routing unit tests** | Test each of Explain / Inform / Guide paths in isolation |
| 4.6 | **Audit logging** | Log only: timestamp, pipeline_status, confidence scores, alert types (severity + type, NOT drug names). 🔴 Drug names are health data under DPDP Act 2023. Never log full OCR text or image bytes. |

### Classification Tiers

| Tier | Trigger | Response |
|------|---------|---------|
| **Explain** | Dosage shorthand decoded | Plain-language timing (e.g., "1 morning, 1 night after food for 5 days") |
| **Inform** | Drug info retrieved from corpus | Verbatim retrieved text + citation (openFDA); always with disclaimer |
| **Guide** | Allergy match, drug-drug or drug-condition alert | High-priority alert with severity + message; always "Discuss with your doctor or pharmacist" |

### 🔴 Medical Safety Rules (non-negotiable)

1. **Never generate new medical text** — Inform tier surfaces retrieved corpus text verbatim only.
2. **Never suppress an alert** — Even low-severity drug-drug interactions must be shown.
3. **Always include disclaimer** — Every API response with medical content must include `medical_disclaimer`.
4. **Low-confidence extractions must be flagged** — `needs_review: true` surfaced clearly in UI.
5. **No dosage advice** — System explains *what is prescribed*, never advises *whether to take it*.
6. **"No alerts" ≠ "safe"** — Absence of alerts must be accompanied by a database-limitation notice.
7. **Audit logs must not contain PHI** — Log metadata only (timestamps, severity, pipeline_status).

### Note on Safety Checks That Need a User Profile

Allergy, pregnancy, and drug-condition checks require a user profile (allergies, conditions,
pregnancy_flag). The user profile form is in Phase 6 (frontend MVP) — see task 6.6.
Without a profile, only drug-drug interaction checks run. The safety layer must handle
`profile=null` gracefully and state: "Provide your health profile for allergy and
condition checks."

### Dependencies

Phase 2 (generic names), Phase 3 (RAG context for drug_interactions, pregnancy, and contraindications).

### Risks

| Risk | Mitigation |
|------|-----------|
| 🔴 Missing drug interaction → false reassurance | Rule 6: always state database limitations. Use openFDA drug_interactions sections (already ingested). |
| 🔴 Hardcoded teratogen list goes stale | Pull from openFDA `pregnancy` and `boxed_warning` sections instead of maintaining a manual list. |
| 🔴 RAG text misidentified as matching another drug | Require word-boundary match + `len(other_med) > 4` check (already present) |
| 🟠 DDInter license is academic-only | Verify license terms; if non-commercial use only, document this restriction. openFDA sections work without DDInter. |

### Definition of Done

- [ ] openFDA `drug_interactions` sections indexed and queried for drug-drug checks
- [ ] openFDA `pregnancy` / `boxed_warning` sections used for pregnancy flags (no hardcoded list)
- [ ] Safety layer handles `profile=null` gracefully with an appropriate message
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
| 5.2 | **Auth via Next.js API route** | Do NOT put an API key in the browser-facing frontend — anyone can read it from DevTools. Frontend calls `POST /api/extract` on the Next.js server, which forwards to the backend with the secret key. The secret never leaves the server. |
| 5.3 | **Rate limiting in the Next.js route** | Do NOT use `slowapi` on the backend — behind the proxy, the backend sees one IP (the Next.js server) for all users, so rate limiting per-IP would throttle everyone combined. Instead, rate-limit in the Next.js API route using the real client IP from request headers. The Next.js proxy route is itself a public endpoint, so it also needs abuse protection. |
| 5.4 | **Fix CORS** | Restrict `allow_origins` to the frontend's actual domain. The backend can further restrict to only accept calls from the Next.js server. |
| 5.5 | **Graceful fallbacks** | If Vision service fails → return `pipeline_status.vision = "failed"` with error details; never return a 500 without detail |
| 5.6 | **Request ID tracing** | Add `X-Request-ID` header; propagate through all service calls |
| 5.7 | **File size / MIME enforcement in gateway** | Enforce ≤ 10MB, `image/jpeg`, `image/png`, `application/pdf` server-side (client-side already does this) |
| 5.8 | **Gemini fallback: explicit user consent** | 🔴 Sending prescription images to the Gemini API means sending PHI to Google. This requires: (a) explicit user opt-in in the UI ("Send to Google AI for analysis?"), (b) checking your Gemini API tier's data handling policy, (c) documenting this in the privacy policy. Default: OFF. |

### Auth & Rate Limiting Flow (Revised)

```
Browser → POST /api/extract (Next.js API route)
   │
   ├─ Rate limit check: 10 req/min per real client IP
   │   (from x-forwarded-for or request.ip)
   │
   └─ Next.js server → POST backend:8000/api/v1/extract
                        with X-API-Key: SECRET (from server env)
```

The user never sees or holds the API key. The backend can optionally validate `X-API-Key`
to reject direct access. Session auth (JWT/cookies) is a v2.1 improvement.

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
- [ ] Rate limiting in Next.js route using real client IP — 11th request returns 429
- [ ] CORS tested: cross-origin request from non-allowed origin rejected
- [ ] Gemini fallback requires explicit user opt-in
- [ ] Integration test: full pipeline end-to-end with a gold set prescription image

---

## Phase 6 — Frontend (MVP)

**Goal:** Surface pipeline output correctly, add human-in-the-loop editing, and provide a session-only user profile form.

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
| 6.6 | **Session-only user profile form** | Collects allergies, chronic conditions, current medications, pregnancy flag. Data stays in browser state (Zustand store) — never sent to the backend for storage, never persisted. Sent as a `profile` JSON field on each `/api/extract` call. This does NOT need user accounts — it's purely session-scoped. Without this, only drug-drug checks run; allergy, pregnancy and drug-condition checks are disabled. |
| 6.7 | **Citations** | Show `safety.inform.citations` as source links |
| 6.8 | **Database limitation notice** | When no alerts are found, display: "No interactions found in our limited database. Always consult your doctor." |
| 6.9 | **Gemini fallback consent UI** | If `GEMINI_FALLBACK=true` is enabled, show a clear opt-in dialog before sending the image to Google |
| 6.10 | **Proxy API route** | `frontend/src/app/api/extract/route.ts` — server-side proxy to backend with secret key + rate limiting |
| 6.11 | **Demo banner** | On any public deployment, show a persistent banner: "Demo only — do not upload real prescriptions containing personal information." |

### Dropped from MVP

| Dropped | Reason |
|---------|--------|
| **Hindi i18n** | next-intl is installed but Hindi NER doesn't exist yet. Defer to v2.1. |
| **WCAG accessibility audit** | Important but not MVP-blocking. Defer to v2.1. |

### Dependencies

Phase 5 (stable API contract).

### Definition of Done

- [ ] Safety alerts displayed for a known drug-drug interaction (test with gold set)
- [ ] `needs_review` flag visible in UI with editable fields
- [ ] Users can edit and confirm extracted medications
- [ ] Session-only profile form works (allergies, pregnancy flag)
- [ ] Profile-dependent safety checks (allergy, pregnancy) fire when profile is provided
- [ ] Database limitation notice shown when no alerts found
- [ ] Pipeline status badges rendered correctly
- [ ] Demo banner displayed on public deployment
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
| Unit: EntityRuler + brand mapping | pytest | Indian brand names recognized |
| Integration: service-to-service | pytest + testcontainers | Vision → Extraction → RAG happy path |
| E2E: browser | Playwright (already in frontend) | Scan page upload → results page |
| Eval: pipeline accuracy | eval_pipeline.py | CER, WER, field accuracy, **silent error rate**, **review rate** |

### CI Jobs — Split by Cost

```yaml
# On every PR:
jobs:
  lint-python           # ruff check + format (exists)
  test-schemas          # schema unit tests (exists)
  test-extraction       # dosage normalizer + NER + EntityRuler (uses OCR fixtures, no EasyOCR)
  test-safety           # safety classifier (uses OCR fixtures, no EasyOCR)
  test-rag              # ingest + retrieve (FAISS in-memory, no EasyOCR)
  lint-frontend         # eslint
  test-frontend         # vitest

# Nightly or manual trigger only (EasyOCR + full pipeline is expensive):
  eval-pipeline-full    # run eval script end-to-end, assert silent_error_rate == 0
  build-docker          # build all 4 service images
```

> Vision/EasyOCR loading is too expensive for per-PR runs. The text-level eval
> (OCR output fixtures → extraction → safety) runs on every PR. The full pipeline eval
> (image → OCR → extraction → RAG → safety) runs nightly or on manual trigger.

### Demo Deployment

> ⚠️ **Fly.io and Railway have changed their free tiers.** Verify current pricing before
> relying on them.

| Option | Notes |
|--------|-------|
| **Hugging Face Spaces (CPU)** | Free, ~16GB RAM. BUT: runs one container, not a compose stack. All services must be bundled into one container (single-process or supervisord), or you need one Space per service. |
| **Self-hosted VPS (Hetzner)** | ~€4/mo, 4GB+ RAM. Runs real docker compose. Cheapest reliable option. |
| **GCP Cloud Run** | Free tier (2M req/mo). EasyOCR adds 30s+ cold start per container. |

> **For HF Spaces:** Create a single `Dockerfile` that runs all four FastAPI services
> behind a lightweight reverse proxy (e.g., Caddy or Nginx), with a build stage that
> pre-seeds the FAISS index and bakes in all model files. This is a demo, not production
> architecture.
>
> **Demo safety:** Show a persistent banner: "Demo only — do not upload real prescriptions
> containing personal information."

### Startup Time Reality Check

> EasyOCR model loading (~15s) + scispaCy model loading (~5s) + SentenceTransformer
> loading (~5s) + FAISS index loading = likely 30–60s just for model initialization.
> Document this, set appropriate health check `start_period` values, and use the
> `/health/ready` endpoint.

### 🔴 Privacy & Security Checklist Before Any Public Deployment

- [ ] No real prescription images in git history
- [ ] `.env` never committed (enforced by `.gitignore` ✓)
- [ ] `CORS allow_origins` restricted to frontend domain
- [ ] Auth routed through Next.js server route (no API key in browser)
- [ ] Rate limiting in Next.js route using real client IP
- [ ] Prescription images deleted from server memory after processing (never persisted)
- [ ] Gemini fallback requires explicit user opt-in (not default)
- [ ] Audit logs contain no PHI (no drug names, OCR text, or image bytes)
- [ ] Privacy policy page reflects actual data handling (placeholder exists in frontend)
- [ ] Terms page reflects actual data handling (placeholder exists in frontend)
- [ ] DPDP Act 2023 (India) compliance reviewed before any public URL is shared
- [ ] "No interactions found" message includes database-limitation notice
- [ ] Demo banner displayed: "Do not upload real prescriptions"

### Definition of Done

- [ ] All per-PR CI jobs green on `main` branch
- [ ] Nightly eval pipeline runs and reports metrics
- [ ] `docker compose up --build` starts all services (actual startup time documented)
- [ ] README quick-start verified on a clean environment
- [ ] Privacy checklist above fully completed before any public URL is shared
- [ ] Demo accessible (HF Spaces single-container or Hetzner VPS)

---

## v2.1 Backlog (Post-MVP)

These items are explicitly deferred from the MVP to keep scope realistic:

| Item | Reason Deferred |
|------|-----------------|
| Redis query cache | Premature; FAISS lookup is already fast at 500 chunks |
| PubMedBERT embeddings | Slower on CPU; MiniLM is sufficient for MVP corpus size |
| Hindi i18n | next-intl installed, but Hindi NER doesn't exist |
| WCAG accessibility audit | Important but not MVP-blocking |
| User accounts + prescription history | Postgres infrastructure exists; auth is placeholder |
| ICD-10 code lookup | Schema has the field; no data source wired |
| Qdrant production mode | FAISS is sufficient for MVP |
| Fine-tuned BioBERT/MedBERT for NER | Requires GPU; v3 upgrade |
| Handwriting fine-tuning (TrOCR) | Major ML effort; v3 |
| Session auth (JWT/cookies) | Next.js proxy is sufficient for MVP |
| WHO EML RAG chunks | Mostly names/forms/strengths; little Inform tier value |

---

## Timeline Summary

> Assumes ~10–15 hours/week (student pace). **MVP = Phases 0–7.**
> Total: ~8 weeks = ~80–120 hours.

| Week | Phase | Focus |
|------|-------|-------|
| 1 | Phase 0 | Gold set (synthetic + real), eval script, baseline numbers |
| 2 | Phase 1 | Vision: A/B test preprocessing, model caching, multi-page PDF |
| 3–4 | Phase 2 | Extraction: `en_ner_bc5cdr_md`, brand data (license verified), dosage fractions |
| 5 | Phase 3 | RAG: FAISS persistence, build-time corpus seeding, per-drug filtering, threshold calibration |
| 6 | Phase 4 | Safety: openFDA interaction/pregnancy sections, disclaimers, false reassurance fix |
| 7 | Phase 5+6 | Gateway hardening + frontend MVP (editable results, session-only profile, safety cards) |
| 8 | Phase 7 | CI expansion (split per-PR vs nightly), demo deployment |

**Critical path:** 0 → 1 → 2 → 3 → 4 → 5 (must be sequential). Phases 6 and 7 can overlap with 5.

---

## Open Questions & Assumptions

| # | Topic | Detail | Status |
|---|-------|--------|--------|
| A1 | Language scope | English + Latin Rx abbreviations only. Hindi Rx deferred to v2.1. | Decided |
| A2 | NER model | `en_ner_bc5cdr_md` (CHEMICAL + DISEASE labels), not `en_core_sci_sm`. Pin spaCy + scispaCy + model versions together. | Decided |
| A3 | Brand recognition | EntityRuler + brand_mapping.csv handles Indian brands. `en_ner_bc5cdr_md` will NOT recognize them — tested separately. | Decided |
| A4 | Vector store | FAISS default with per-drug chunk-ID index. Qdrant deferred to v2.1. | Decided |
| A5 | Corpus seeding | At Docker build time (or mounted volume), not at first boot. | Decided |
| A6 | Auth | Next.js server route proxy (no API key in browser). JWT/sessions deferred to v2.1. | Decided |
| A7 | Rate limiting | In the Next.js API route using real client IP, NOT in the backend via slowapi. | Decided |
| A8 | Gemini fallback | Requires explicit user opt-in (PHI sent to Google). Default OFF. | Decided |
| A9 | Audit logs | Metadata only — no drug names or OCR text (DPDP Act 2023 compliance). | Decided |
| A10 | Gold standard | Human-annotated labels are the gold standard. Gemini is a "baseline." | Decided |
| A11 | Teratogen/pregnancy checks | Pull from openFDA `pregnancy` / `boxed_warning` sections. No hardcoded list. | Decided |
| A12 | Safety metrics | Silent error rate + review rate tracked as a pair. "No known silent errors" on the gold set, not a safety guarantee. | Decided |
| A13 | User profile | Session-only (Zustand store), no accounts needed. Sent per-request, never stored server-side. | Decided |
| A14 | Demo deployment | HF Spaces single-container or Hetzner VPS. Compose stack doesn't map 1:1 to Spaces. | Decided |
| A15 | WHO EML | Useful for brand→generic reference but NOT ingested as RAG chunks (too thin for Inform tier). | Decided |
| Q1 | Kaggle A-Z dataset license | May have been scraped from a commercial pharmacy site. Verify before using. | Open |
| Q2 | DDInter license | Academic-only. Compatible with this project? openFDA sections work without it. | Open |
| Q3 | Image storage | Should images be stored (with consent) for model improvement? Currently no. | Open |
| Q4 | ICD-10 codes | `DiagnosisItem.icd10_code` in the schema but never populated. Pursue in v2.1? | Open |
| Q5 | Gemini model name | `gemini-3.6-flash` in `.env.example` — verify against Google's current model list. Don't trust any assumed name. | Open |
