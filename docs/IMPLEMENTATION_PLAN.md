# MediScript-AI v2 — Implementation Plan

> **Student project constraints:** All tooling is free/open-source unless a cost is explicitly flagged.
> Medical-safety and privacy risks are marked 🔴 (critical) or 🟠 (important).

---

## Table of Contents

1. [Current State Baseline](#0-current-state-baseline)
2. [Phase 1 — Vision Service (OCR + Preprocessing)](#phase-1--vision-service-ocr--preprocessing)
3. [Phase 2 — Extraction Service (NER + Dosage Normalizer)](#phase-2--extraction-service-ner--dosage-normalizer)
4. [Phase 3 — RAG Service (Vector Store + Corpus)](#phase-3--rag-service-vector-store--corpus)
5. [Phase 4 — Safety Layer](#phase-4--safety-layer)
6. [Phase 5 — Gateway Orchestration & Error Handling](#phase-5--gateway-orchestration--error-handling)
7. [Phase 6 — Frontend Polish](#phase-6--frontend-polish)
8. [Phase 7 — Evaluation & Gemini Baseline](#phase-7--evaluation--gemini-baseline)
9. [Phase 8 — Testing, CI/CD & Deployment](#phase-8--testing-cicd--deployment)
10. [Timeline Summary](#timeline-summary)
11. [Open Questions & Assumptions](#open-questions--assumptions)

---

## 0 — Current State Baseline

### What exists

| Component | File(s) | State |
|-----------|---------|-------|
| **Gateway** | `services/backend-api/app/main.py` | Working, but defaults `USE_LEGACY_GEMINI=true` — real pipeline is wired but disabled |
| **Vision** | `services/vision/app/main.py` + `engine.py` | Structurally complete; `EasyOCREngine` and `GoogleVisionEngine` implemented; preprocessor (OpenCV resize, grayscale, denoise) in place |
| **Extraction** | `services/extraction/app/main.py` + `dosage_normalizer.py` | spaCy + EntityRuler wired; dosage normalizer handles 1-0-1, OD, BD, TDS, QID, HS, SOS, PRN, STAT; brand_mapping.csv is a stub (10 rows) |
| **RAG** | `services/rag/app/main.py` + `vector_store.py` | FAISS and Qdrant backends implemented; corpus NOT seeded at boot |
| **Safety** | `services/backend-api/app/safety/classifier.py` | 3-tier (Explain → Inform → Guide), allergy + drug-drug + drug-condition checks; interactions.yaml has only 3 entries |
| **Schemas** | `schemas/prescription.py`, `schemas/rag.py`, `schemas/raw_text.py` | Rich Pydantic v2 models defined but NOT yet used by the microservices |
| **Frontend** | `frontend/` | Next.js 16 + React 19 + Tailwind 4 + Zustand; scan page, results page, landing page; hooks backend at `NEXT_PUBLIC_API_URL` |
| **Corpus ingest** | `scripts/ingest_corpus.py` | Fetches from openFDA and POSTs to `/ingest`; not wired into startup |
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
10. Frontend sends full image to the backend without client-side compression/validation

---

## Phase 1 — Vision Service (OCR + Preprocessing)

**Goal:** Produce reliable line-level text with bounding boxes and per-line confidence from prescription images (printed and handwritten).

### Tasks

| # | Task | Detail |
|---|------|--------|
| 1.1 | **Choose OCR engine** | Default to EasyOCR (free, offline); add env-switch for Google Vision (paid, ~$1.50/1000 images) |
| 1.2 | **Enhance preprocessor** | Add adaptive thresholding, deskew (Hough transform), border crop, CLAHE contrast |
| 1.3 | **PDF multi-page support** | Currently only reads page 0; loop over all pages and concatenate lines |
| 1.4 | **Persist FAISS index to disk** | Save/load `.index` + `.pkl` on startup |
| 1.5 | **EasyOCR model caching** | Bake model files into Docker image to avoid download at runtime |
| 1.6 | **Add `/health/ready` endpoint** | Returns 503 until OCR engine is loaded |

### Tech Choices

| Choice | Justification |
|--------|---------------|
| **EasyOCR (default)** | Free, Python-native, handles handwriting reasonably well, no cloud dependency |
| **Google Cloud Vision (opt-in)** | Best accuracy for printed and handwritten text; costs ~$1.50/1000 images (flag for future upgrade) |
| **OpenCV** | Already used for preprocessing; free, battle-tested |
| **PyMuPDF (fitz)** | Already imported; best free Python PDF library |
| **Tesseract** | Rejected — worse accuracy than EasyOCR on handwritten text |

### Preprocessing Pipeline (enhanced)

```
Raw bytes
   → PDF? → PyMuPDF → rasterize @ 300 DPI → JPEG bytes
   → OpenCV decode
   → Resize cap (max 2000px side)
   → Grayscale
   → Deskew (Hough line transform, rotate if skew > 0.5°)
   → CLAHE contrast enhancement
   → Adaptive thresholding
   → fastNlMeansDenoising
   → EasyOCR readtext(detail=1)
   → [{text, bbox, confidence}, ...]
```

### Dependencies

None (Phase 1 is standalone).

### Risks

| Risk | Mitigation |
|------|-----------|
| 🔴 Low OCR accuracy on handwritten Rx → wrong drug names | Add `needs_review=true` flag when OCR confidence < 0.6 |
| 🟠 EasyOCR first-load is 10–30s | Pre-load at startup; `/health/ready` returns 503 until ready |
| 🟠 Very large prescription scans (>10MB) | Client-side size cap already in frontend; also enforce in gateway |

### Definition of Done

- [ ] EasyOCR extracts text from a sample printed prescription with <= 10% CER
- [ ] Preprocessor reduces WER by >= 10% on a noisy/skewed test image
- [ ] Multi-page PDF returns lines from all pages
- [ ] `/health/ready` returns 200 only after model loaded
- [ ] Unit test coverage >= 80% for `preprocess_image()`

---

## Phase 2 — Extraction Service (NER + Dosage Normalizer)

**Goal:** Turn raw OCR lines into structured `ExtractedMedication` objects with generic names, normalized dosage, and confidence scores.

### Tasks

| # | Task | Detail |
|---|------|--------|
| 2.1 | **Upgrade spaCy model** | Switch to `en_core_sci_sm` (scispaCy) for medical NER |
| 2.2 | **Expand EntityRuler patterns** | Load all brand names from an expanded `brand_mapping.csv` |
| 2.3 | **Expand brand_mapping.csv** | Scrape WHO EML + CIMS India list; target >= 500 Indian brand names |
| 2.4 | **Improve dosage normalizer** | Add: AC/PC, half-tablet fractions, QHS, weekly (OW), fortnight (Q2W), ENT/ophthalmic drops |
| 2.5 | **Strength regex** | Extract strength reliably (500mg, 1g, 1000IU, 250mg/5ml) |
| 2.6 | **Diagnosis heuristics** | Improve Dx detection: keyword list (c/o, k/c/o, dx:), NER DISEASE entities |
| 2.7 | **Align with canonical schemas** | Use `schemas/prescription.py` `MedicationItem` as the response model |

### Tech Choices

| Choice | Justification |
|--------|---------------|
| **scispaCy `en_core_sci_sm`** | Free; trained on biomedical text; recognises drug, disease, anatomy entities |
| **rapidfuzz** | Already used; fast fuzzy matching for brand name lookup |
| **Custom EntityRuler patterns** | Rule-based patterns for Indian brand names; zero extra cost |
| **BioBERT / MedBERT** | Rejected for v2 — requires GPU or slow on CPU; add in v3 |

### Dosage Normalizer Additions

```
New abbreviations: OW (once weekly), BW (twice weekly), OM (every morning),
ON (every night), QHS (bedtime), Q4H/Q6H/Q8H, INJ IM/IV, gtt (drops)

Fractions: "1/2 - 0 - 1/2" → morning: "0.5", night: "0.5"
           "½" → 0.5
```

### Dependencies

Phase 1 (must receive OCR line objects).

### Risks

| Risk | Mitigation |
|------|-----------|
| 🔴 Wrong drug name → wrong generic → wrong safety check | Confidence threshold + `needs_review` flag |
| 🟠 scispaCy model not in Docker image | Download in Dockerfile; pin version |
| 🟠 Brand mapping misses → generic_name = null | RAG query falls back to raw name; always surface `needs_review=true` |

### Definition of Done

- [ ] Field-level accuracy >= 75% on a 20-prescription test set
- [ ] Dosage normalizer unit tests cover all 10+ abbreviation types
- [ ] `brand_mapping.csv` has >= 100 rows (200+ preferred for Indian market)
- [ ] `generic_name` populated for >= 70% of medications in test set

---

## Phase 3 — RAG Service (Vector Store + Corpus)

**Goal:** Provide grounded, cited drug information retrieved from openFDA and WHO EML. No hallucinated answers.

### Tasks

| # | Task | Detail |
|---|------|--------|
| 3.1 | **Persist FAISS index** | Save/load `faiss_store/index.bin` + `faiss_store/chunks.pkl` on startup |
| 3.2 | **Auto-seed corpus on first boot** | If index is empty, run ingest automatically with `--limit 500` |
| 3.3 | **Expand corpus sources** | openFDA labels (already done) + WHO EML PDFs (parse with PyMuPDF) + NHS BNF summaries |
| 3.4 | **Indian drug coverage** | Augment with CIMS India data; ensure the 500 brand-mapped drugs have RAG chunks |
| 3.5 | **Chunking strategy** | Per-section chunking already done; add overlap (128 tokens) to avoid cut-off context |
| 3.6 | **Embedding model** | Upgrade to `pritamdeka/S-PubMedBert-MS-MARCO` for biomedical queries |
| 3.7 | **Cache frequent queries** | Redis `GET/SET` with 24h TTL keyed by `sha256(query + filters)` |

### Tech Choices

| Choice | Justification |
|--------|---------------|
| **FAISS (default)** | Free, local, no server needed — perfect for student/dev |
| **Qdrant (production opt-in)** | Free open-source; supports filtered search natively |
| **`pritamdeka/S-PubMedBert-MS-MARCO`** | Free HuggingFace model; fine-tuned on biomedical + retrieval tasks |
| **openFDA API** | Free, authoritative US FDA drug labels |
| **WHO EML PDFs** | Free; globally relevant essential medicines list |

### Dependencies

Phase 2 (generic names from extraction are used as filters in RAG queries).

### Risks

| Risk | Mitigation |
|------|-----------|
| 🔴 RAG returns irrelevant chunk → wrong drug info displayed | Minimum score threshold (0.3); always show citation; only return retrieved text, never generate |
| 🟠 openFDA corpus is US-focused | Supplement with CIMS/Indian pharmacopoeia data |
| 🟠 Embedding model slow on CPU | Cache embeddings at ingest time |

### Definition of Done

- [ ] >= 500 openFDA drug label chunks ingested and persisted across restarts
- [ ] Retrieval returns relevant chunk for >= 80% of test queries (top-5 precision)
- [ ] Redis cache reduces repeat query latency by >= 50%
- [ ] `/ingest` and `/retrieve` have integration tests

---

## Phase 4 — Safety Layer

**Goal:** Classify and surface risk alerts (allergy, drug-drug, drug-condition) using the 3-tier system. Never suppress; always disclaim.

### Tasks

| # | Task | Detail |
|---|------|--------|
| 4.1 | **Expand interactions.yaml** | Add 50+ high-frequency interactions for Indian prescriptions |
| 4.2 | **Pregnancy / age-band checks** | Flag known teratogens if `pregnancy_flag=true` |
| 4.3 | **Disclaimer enforcement** | Every `inform` and `guide` response must include the medical disclaimer — make it non-optional |
| 4.4 | **Tier routing unit tests** | Test each of Explain / Inform / Guide paths in isolation |
| 4.5 | **Audit logging** | Log every safety alert (not the full image) to Postgres |

### Classification Tiers

| Tier | Trigger | Response |
|------|---------|---------|
| **Explain** | Dosage shorthand decoded | Plain-language timing |
| **Inform** | Drug info retrieved from corpus | Evidence text + citation; always with disclaimer |
| **Guide** | Allergy match, drug-drug or drug-condition alert | High-priority alert with severity; always "Consult your doctor" |

### Medical Safety Rules (non-negotiable)

1. 🔴 **Never generate new medical text** — Inform tier only surfaces retrieved corpus text verbatim.
2. 🔴 **Never suppress an alert** — Even low-severity drug-drug interactions must be shown.
3. 🔴 **Always include disclaimer** — Every API response with medical content must include `medical_disclaimer`.
4. 🔴 **Low-confidence extractions must be flagged** — `needs_review: true` surfaced clearly in UI.
5. 🔴 **No dosage advice** — System explains *what is prescribed*, never advises *whether to take it*.

### Dependencies

Phase 2 (generic names), Phase 3 (RAG context).

### Definition of Done

- [ ] interactions.yaml has >= 50 curated entries
- [ ] Pregnancy flags tested against 5 known teratogens
- [ ] Every API response with medications includes `medical_disclaimer`
- [ ] Safety tier unit tests: >= 10 tests per tier

---

## Phase 5 — Gateway Orchestration & Error Handling

**Goal:** Harden the Backend-API: flip the pipeline default, add auth, rate limiting, and graceful fallbacks.

### Tasks

| # | Task | Detail |
|---|------|--------|
| 5.1 | **Set `USE_LEGACY_GEMINI=false`** | Flip the default; Gemini path becomes the opt-in fallback |
| 5.2 | **API key auth** | Add `X-API-Key` header validation |
| 5.3 | **Rate limiting** | Use `slowapi` on `/api/v1/extract`: 10 req/min per IP |
| 5.4 | **Fix CORS** | Restrict `allow_origins` to the frontend's actual domain |
| 5.5 | **Graceful fallbacks** | If Vision service fails → return `pipeline_status.vision = "failed"` with error details |
| 5.6 | **Request ID tracing** | Add `X-Request-ID` header; propagate through all service calls |
| 5.7 | **File size / MIME enforcement** | Enforce <= 10MB, `image/jpeg`, `image/png`, `application/pdf` |
| 5.8 | **Gemini as fallback** | If pipeline confidence < threshold, optionally re-run with Gemini |

### Dependencies

Phases 1–4 all complete before pipeline default is flipped.

### Definition of Done

- [ ] `USE_LEGACY_GEMINI=false` in `docker-compose.yml`
- [ ] Rate limiting tested: 11th request returns 429
- [ ] CORS tested: cross-origin request from non-allowed origin rejected
- [ ] Integration test: full pipeline end-to-end with a sample prescription image

---

## Phase 6 — Frontend Polish

**Goal:** Surface pipeline output correctly in the already-built Next.js frontend.

> **Note:** The frontend is **already Next.js 16 + React 19 + Tailwind 4** — the "Streamlit → Next.js migration" is already complete. Focus is on connecting new pipeline output to the existing UI.

### Tasks

| # | Task | Detail |
|---|------|--------|
| 6.1 | **Display `pipeline_status`** | Show which pipeline stages ran (badges: Vision / Extraction / RAG / Legacy) |
| 6.2 | **Safety alert cards** | Render `safety.alerts` with severity colour-coding (HIGH=red, CAUTION=amber, INFO=blue) |
| 6.3 | **`needs_review` indicator** | Highlight medications with `needs_review: true` prominently |
| 6.4 | **Explain tier UI** | Render `safety.explain` text as a friendly dosage card |
| 6.5 | **Citations** | Show `safety.inform.citations` as source links |
| 6.6 | **User profile form** | Optional profile form (allergies, conditions, current meds) before analysis |
| 6.7 | **i18n groundwork** | `next-intl` already installed; add Hindi locale strings for top 10 UI labels |
| 6.8 | **Accessibility** | WCAG AA compliance; tested with axe |

### Definition of Done

- [ ] Safety alerts displayed for a known drug-drug interaction (Paracetamol + Alcohol)
- [ ] `needs_review` flag visible in UI for low-confidence extractions
- [ ] Pipeline status badges rendered correctly
- [ ] Vitest coverage >= 70% for new components
- [ ] Passes axe accessibility scan with 0 critical violations

---

## Phase 7 — Evaluation & Gemini Baseline

**Goal:** Measure pipeline quality; use Gemini as an optional gold-standard baseline.

### Metrics

| Metric | Tool | Target |
|--------|------|--------|
| **OCR Character Error Rate (CER)** | `jiwer` | <= 10% on printed Rx |
| **OCR Word Error Rate (WER)** | `jiwer` | <= 15% on handwritten Rx |
| **Medication name accuracy (field-level)** | Custom eval | >= 75% exact match |
| **Dosage normalizer accuracy** | Pytest fixtures | >= 90% on known shorthand |
| **RAG top-5 precision** | Manual annotation | >= 80% |
| **End-to-end latency (p95)** | `locust` load test | <= 10s per request on CPU |

### Privacy for Test Set

🔴 **Never commit real prescription images to git.** Store test images locally or in private encrypted storage only. Use synthetic/generated prescriptions for public test sets.

### Gemini as Baseline

```
GEMINI_FALLBACK=true  → both pipeline and Gemini run;
                         results returned with source="pipeline"|"gemini"
```

### Definition of Done

- [ ] Eval script runs against 20-prescription test set
- [ ] CER, WER, field-level accuracy metrics printed to console
- [ ] Pipeline vs. Gemini comparison table produced

---

## Phase 8 — Testing, CI/CD & Deployment

**Goal:** Automated tests, robust CI pipeline, and a one-command dev setup.

### Testing Strategy

| Layer | Framework | Coverage Target |
|-------|-----------|-----------------|
| Unit: dosage normalizer | pytest | 100% of abbreviation cases |
| Unit: safety classifier | pytest | >= 80% |
| Unit: vector store | pytest | >= 70% |
| Integration: service-to-service | pytest + testcontainers | Vision → Extraction → RAG happy path |
| E2E: browser | Playwright (already in frontend) | Scan page upload → results page |
| Load | locust | 10 concurrent users, p95 <= 10s |

### Expanded CI Jobs

```yaml
jobs:
  lint-python           # ruff check + format (exists)
  test-schemas          # schema unit tests (exists)
  test-vision           # vision service pytest
  test-extraction       # dosage normalizer + NER
  test-rag              # ingest + retrieve
  test-safety           # safety classifier
  integration-test      # docker compose up → end-to-end
  lint-frontend         # eslint
  test-frontend         # vitest
  build-docker          # build all 4 images
```

### Deployment Options (Free Tier)

| Option | Cost | Notes |
|--------|------|-------|
| **Fly.io** | Free tier (256MB RAM) | Best free tier limits; supports multi-service |
| **Railway** | Free tier (512MB RAM) | Good for student projects; supports Docker Compose |
| **Render** | Free tier (512MB RAM) | Spins down after 15min inactivity |
| **Self-hosted VPS** | ~$5/mo (Hetzner) | Most control; EasyOCR needs ~1GB RAM |
| **GCP Cloud Run** | Free tier (2M req/mo) | Pay-per-use; EasyOCR model in container adds cold start |

> **Recommendation:** Deploy backend-api + extraction + rag on Fly.io free tier. Run vision locally (EasyOCR is too heavy for 256MB free tier). OR use `USE_LEGACY_GEMINI=true` with Gemini Vision in production until a GPU instance is affordable.

### Privacy & Security Checklist Before Any Public Deployment

- [ ] No real prescription images in git history
- [ ] `.env` never committed (enforced by `.gitignore`)
- [ ] `CORS allow_origins` restricted to frontend domain
- [ ] API key auth on `/api/v1/extract`
- [ ] Rate limiting enabled
- [ ] Prescription images deleted from server memory after processing (never persisted to disk unless user explicitly requests history)
- [ ] Privacy policy page live (placeholder exists in frontend)
- [ ] Terms page live (placeholder exists in frontend)
- [ ] Log only metadata (timestamp, pipeline_status, confidence) — never log full OCR text or image bytes

### Definition of Done

- [ ] All CI jobs green on `main` branch
- [ ] `docker compose up --build` starts all services within 60s on a fresh machine
- [ ] README quick-start verified on a clean environment
- [ ] Privacy checklist above fully completed before any public URL is shared

---

## Timeline Summary

> Assumes ~10–15 hours/week (student pace).

| Week | Phase |
|------|-------|
| 1–2 | Phase 1 — Vision + Preprocessing hardening |
| 3–4 | Phase 2 — Extraction + NER upgrade + brand mapping expansion |
| 5–6 | Phase 3 — RAG persistence + corpus seeding + embedding upgrade |
| 7 | Phase 4 — Safety layer expansion + tests |
| 8 | Phase 5 — Gateway hardening + flip pipeline default |
| 9 | Phase 6 — Frontend connection to new API output |
| 10 | Phase 7 — Evaluation + Gemini baseline comparison |
| 11–12 | Phase 8 — CI expansion + deployment |

**Critical path:** 1 → 2 → 3 → 4 → 5 (must be sequential). Phases 6, 7, 8 can overlap.

---

## Open Questions & Assumptions

| # | Question / Assumption | Status |
|---|-----------------------|--------|
| A1 | Assumes prescriptions are primarily English + standard Latin abbreviations (OD, BD, TDS). Hindi prescriptions are out of scope for v2. | Assumption |
| A2 | `USE_LEGACY_GEMINI=true` in the original repo; plan is to flip it in Phase 5 after pipeline is validated. | Decision |
| A3 | FAISS is used as the default vector store (not Qdrant) to avoid running a separate container on a student machine. | Decision |
| A4 | scispaCy `en_core_sci_sm` is the NER upgrade path; a fine-tuned BioBERT/MedBERT is a v3 consideration. | Decision |
| Q1 | Should prescription images be stored (with consent) for model improvement? Currently no — deleted after processing. | Open |
| Q2 | Is ICD-10 code lookup in scope? `DiagnosisItem.icd10_code` is in the schema but never populated. | Open |
| Q3 | Multi-language support (Hindi Rx)? EasyOCR supports Hindi; NER model does not. | Open |
| Q4 | Should there be a user accounts system (login, prescription history)? Postgres is set up but no auth exists. | Open |
| Q5 | openFDA labels are US drug labels. For India, CIMS or Indian pharmacopoeia data would be more accurate — can we access these freely? | Open |
