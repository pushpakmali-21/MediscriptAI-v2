# MediScript-AI v2 — Real Pipeline Implementation

> **This is the real implementation.**
> The original demo repo ([pushpakmali-21/MediscriptAI](https://github.com/pushpakmali-21/MediscriptAI)) bypasses the pipeline by sending images directly to the Gemini API. This v2 repo replaces that shortcut with a proper microservice architecture.

---

## Architecture

```
Client (Next.js)
     │  POST /api/v1/extract  (multipart image)
     ▼
┌─────────────────────────────────┐
│  Gateway / Backend-API  :8000   │  FastAPI orchestrator
└──────────────┬──────────────────┘
               │
     ┌─────────┴─────────┐
     ▼                   ▼
┌──────────┐       ┌────────────┐
│  Vision  │       │  Extraction│
│  :8001   │──────▶│   :8002    │
│ EasyOCR  │       │ spaCy NER  │
│  OpenCV  │       │ dosage norm│
└──────────┘       └─────┬──────┘
                         │
                         ▼
                  ┌────────────┐
                  │    RAG     │
                  │   :8003    │
                  │ FAISS/     │
                  │ Qdrant     │
                  └─────┬──────┘
                        │
                        ▼
               ┌────────────────┐
               │  Safety Layer  │
               │ (in-process)   │
               │ 3-tier routing │
               └────────────────┘
```

## Services

| Service | Port | Responsibility |
|---------|------|----------------|
| `backend-api` | 8000 | Gateway, orchestration, safety checks |
| `vision` | 8001 | Image preprocessing (OpenCV) + EasyOCR |
| `extraction` | 8002 | spaCy NER, dosage normalizer, brand→generic mapping |
| `rag` | 8003 | FAISS/Qdrant vector store, openFDA corpus retrieval |
| `postgres` | 5432 | Audit logs, prescription history |
| `redis` | 6379 | Rate limiting, job queue |

## Quick Start

```bash
# 1. Copy and fill in environment variables
cp .env.example .env

# 2. Start all services
docker compose up --build

# 3. Seed the RAG corpus (first time only)
python scripts/ingest_corpus.py --limit 100

# 4. Start the frontend
cd frontend && npm install && npm run dev
```

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `USE_LEGACY_GEMINI` | `true` | Set `false` to enable the real pipeline |
| `OCR_ENGINE` | `easyocr` | `easyocr` or `google` (requires GCP credentials) |
| `VECTOR_STORE` | `faiss` | `faiss` (local) or `qdrant` (needs Qdrant container) |
| `GEMINI_API_KEY` | — | Only needed when `USE_LEGACY_GEMINI=true` |
| `SPACY_MODEL` | `en_core_web_sm` | Swap for `en_core_sci_sm` for better medical NER |

## Implementation Plan

See [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md) for the full phased plan.

## Medical Disclaimer

> MediScript-AI is an informational tool **only**. It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider before making any medical decisions. Prescription images may contain sensitive personal health information — handle with care and ensure compliance with applicable privacy laws (DPDP Act 2023 in India, HIPAA if deployed in the US).

---

*Demo repo: [pushpakmali-21/MediscriptAI](https://github.com/pushpakmali-21/MediscriptAI)*
