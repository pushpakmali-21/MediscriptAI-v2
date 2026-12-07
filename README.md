# MediScript-AI v2 — Local Offline Medical Report & Prescription RAG

**100% private, offline-first medical document interpreter** built with **Ollama** (`gemma:7b`, `qwen3.5:4b`, `nomic-embed-text`), **FAISS**, **FastAPI**, and **Next.js**.

Upload a **biopsy/cancer pathology report, lab panel, radiology report, or handwritten prescription** (PDF, image, or pasted text). All extraction, medical glossary retrieval, plain-English translation, and follow-up Q&A run locally on your machine with zero cloud LLM calls.

---

## Architecture

```
Client (Next.js :3000 — /scan & /results/[id])
     │  POST /api/v1/explain-report | /api/v1/chat | /api/v1/extract
     ▼
┌────────────────────────────────────────────────────────────────┐
│  Gateway / Backend-API (:8000)                                 │
│  • Multi-page PDF & Image Extraction (PyMuPDF + EasyOCR +      │
│    Ollama qwen3.5:4b VLM for handwriting/scanned pages)        │
│  • Document Classifier (pathology_biopsy, lab_report,          │
│    radiology, prescription, general_clinical)                  │
│  • Medical Term, Biomarker & 234-Brand Extractor               │
│  • 3-Tier Safety Routing (Explanation / Info / Doctor Redirect)│
└──────────────┬────────────────────────────────┬────────────────┘
               │                                │
               ▼                                ▼
┌───────────────────────────────┐  ┌─────────────────────────────┐
│  Local RAG Service (:8003)    │  │  Local Ollama (:11434)      │
│  • Persistent FAISS / Qdrant  │  │  • gemma:7b (Explain & Chat)│
│  • Hybrid Term + Vector Search│  │  • qwen3.5:4b (Vision OCR)  │
│  • 10,058-Chunk Medical Corpus│  │  • nomic-embed-text (Embed) │
└───────────────────────────────┘  └─────────────────────────────┘

Optional Microservices & Storage (Docker):
  vision (:8001) · extraction (:8002) · postgres (:5432) · redis (:6379)
```

---

## Services & Endpoints

| Service / Layer | Port | Responsibility |
| :--- | :--- | :--- |
| `frontend` | `3000` | Next.js UI (`/scan` upload/paste + `/results/[id]` split viewer, plain-English summary, glossary cards, medications, and grounded Q&A chat) |
| `backend-api` | `8000` | Orchestration gateway (`GET /health`, `POST /api/v1/explain-report`, `POST /api/v1/chat`, `POST /api/v1/extract`), safety classifier, and direct FAISS fallback |
| `rag` | `8003` | Persistent FAISS/Qdrant store (`GET /health`, `GET /stats`, `POST /reset`, `POST /ingest`, `POST /retrieve`) with hybrid term/alias + cosine retrieval |
| `vision` | `8001` | Multi-page PDF/image preprocessing (`OpenCV`) + `EasyOCR` + `OllamaVLMEngine` (`qwen3.5:4b`) |
| `extraction` | `8002` | `spaCy` NER, 2-line sliding-window dosage normalizer, and brand-to-generic mapping |
| `postgres` / `redis` | `5432` / `6379` | Infrastructure containers for persistence and caching in `docker-compose.yml` |

---

## Local Medical Corpus & De-Identified Samples

- **`data/corpus/` (10,058 indexed chunks / 11,222 lookup terms):**
  - `nci_cancer_terms.json` — **9,416** patient-friendly oncology, pathology, staging, and biopsy terms from the NCI Dictionary of Cancer Terms
  - `openfda_drugs.json` — **423** drug monograph chunks from OpenFDA
  - `regional_brands_glossary.json` — **143** grouped brand-to-generic entries built from **234** regional brands in [`services/extraction/app/brand_mapping.csv`](services/extraction/app/brand_mapping.csv)
  - `medlineplus_guides.json` — **52** MedlinePlus lab test, imaging, and clinical topic summaries
  - `core_pathology_and_shorthand.json` — **24** curated core pathology, lab, radiology, prescription shorthand, and essential medication records
- **`data/samples/`:**
  - **9** de-identified public clinical reports (`harishnair04/mtsamples`) across pathology, oncology, and radiology in `data/samples/reports/`
  - **3** synthetic de-identified prescription fixtures (`.png`, `.txt`, and scanned image-only `.pdf`) in `data/samples/prescriptions/` (cataloged in [`data/samples/manifest.json`](data/samples/manifest.json))

---

## Quick Start (100% Local Offline AI with Ollama)

1. **Pull the local Ollama models (one-time while online):**
   ```bash
   ollama pull gemma:7b
   ollama pull qwen3.5:4b
   ollama pull nomic-embed-text
   ```

2. **Start the local stack (RAG `:8003` + Backend API `:8000` + Next.js `:3000`):**
   ```bash
   ./scripts/start_local.sh
   ```
   If `data/vector_store/index.faiss` does not exist yet, `start_local.sh` automatically indexes `data/corpus/` first. Then open [http://localhost:3000/scan](http://localhost:3000/scan) to upload reports/prescriptions or paste report text.

3. **Optional Corpus Refresh & Re-Indexing:**
   ```bash
   # One-time online fetch (NCI full dictionary + MedlinePlus + OpenFDA + regional brands)
   .venv/bin/python3 scripts/fetch_medical_corpus.py --source all --nci-limit 0

   # Offline ingestion into data/vector_store/
   .venv/bin/python3 scripts/ingest_medical_kb.py --direct --reset
   ```

## Quick Start (Docker)

```bash
cp .env.example .env
docker compose up --build

# Start the frontend
cd frontend && npm install && npm run dev
```

*(Containers connect to your host Ollama server via `http://host.docker.internal:11434`.)*

---

## Configuration

| Variable | Default | Description |
| :--- | :--- | :--- |
| `USE_LOCAL_LLM` | `true` | Run report explanation, chat, and extraction locally via Ollama |
| `USE_LEGACY_GEMINI` | `false` | Optional cloud Gemini fallback (only active when `USE_LOCAL_LLM=false`) |
| `USE_LOCAL_VLM_OCR` | `true` | Enable local Ollama vision model fallback for handwritten/scanned documents |
| `OLLAMA_URL` | `http://localhost:11434` | Local Ollama server endpoint |
| `OLLAMA_MODEL` | `gemma:7b` | Local LLM for plain-English explanations and follow-up Q&A |
| `OLLAMA_VLM_MODEL` | `qwen3.5:4b` | Local vision model for handwritten prescriptions and scanned pages |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Local embedding model used by the RAG store |
| `EMBEDDING_PROVIDER` | `ollama` | `ollama` or `sentence_transformer` |
| `VECTOR_STORE` | `faiss` | `faiss` (disk-persisted in `data/vector_store/`) or `qdrant` |
| `OCR_ENGINE` | `hybrid` | `hybrid` (`EasyOCR` + `qwen3.5:4b` fallback), `ollama_vlm`, `easyocr`, or `google` |
| `HF_HUB_OFFLINE` | `1` | Enforce offline mode when using HuggingFace caches |
| `ALLOWED_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Allowed CORS origins for `backend-api` |
| `SPACY_MODEL` | `en_core_web_sm` | NLP model used by the extraction service |
| `GEMINI_API_KEY` | — | Only needed if opting into cloud Gemini fallback |

---

## Verification & Evaluation

```bash
# Python lint, formatting, and test suites
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/python3 -m pytest schemas/tests/ services/backend-api/tests/ services/rag/tests/ -v
.venv/bin/python3 -m pytest scripts/tests/ -v
PYTHONPATH=services/extraction .venv/bin/python3 -m pytest services/extraction/tests/ -v

# RAG retrieval Recall@5 & 3-tier safety routing evaluation
.venv/bin/python3 eval/run_rag_eval.py

# Frontend TypeScript & Vitest checks
cd frontend && npx tsc --noEmit && npm test -- --run
```

---

## Implementation Plan

See [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md) and [`MediScript_AI_Implementation_Blueprint.md`](MediScript_AI_Implementation_Blueprint.md) for architecture and milestone planning details.

## Medical Disclaimer

> MediScript-AI is an educational and informational tool **only**. It does not diagnose diseases, predict prognosis, or recommend starting, stopping, or changing medications or dosages. Always consult a qualified doctor or oncologist regarding your clinical findings and care plan. Medical reports and prescription images may contain sensitive personal health information — keep processing local and de-identify any shared test data.
