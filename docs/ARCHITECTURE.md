# MediScript-AI Architecture

MediScript-AI is a **100% local-first, privacy-hardened medical document interpreter** built with **Next.js**, **FastAPI**, **FAISS**, **PostgreSQL/SQLite**, **Redis**, and **Ollama** (`gemma:7b`, `qwen3.5:4b`, `nomic-embed-text`).

It supports two runtime topologies using the same codebase:
1. **Local Standalone Mode** (`./scripts/start_local.sh`, `USE_LOCAL_LLM=true`): `backend-api` runs PyMuPDF/EasyOCR/VLM extraction, local FAISS retrieval fallback, and Ollama calls directly on localhost.
2. **Hardened Docker Compose Mode** (`docker-compose.yml` + optional `docker-compose.prod.yml`): separates public ingress from an isolated `internal_net` (`internal: true`) housing `postgres`, `redis`, `vision`, `extraction`, and `rag`.

---

## 1. System & Network Architecture

```mermaid
flowchart TB
    User["Patient / Caregiver Browser"]

    subgraph Edge["Edge / TLS Layer (docker-compose.prod.yml)"]
        Caddy["Caddy 2.8 (:80, :443) - TLS, HSTS, 15 MB cap"]
    end

    subgraph PublicNet["public_net"]
        FE["frontend (:3000) - Next.js 16 App Router + Zustand (in-memory)"]
        BE["backend-api (:8000) - FastAPI Gateway, Auth, D2 Crypto, 3-Tier Safety"]
    end

    subgraph InternalNet["internal_net (internal: true - No Host Ports)"]
        PG[("postgres (:5432) - Users, Refresh Tokens, Encrypted Profiles, Docs, Chats")]
        RD[("redis (:6379) - Doc Cache & Rate Limit Store")]
        VIS["vision (:8001) - OpenCV + PyMuPDF + EasyOCR + VLM Fallback"]
        EXT["extraction (:8002) - spaCy NER + Dosage Normalizer + 234 Brands"]
        RAG["rag (:8003) - Hybrid Term/Alias + FAISS Vector Store"]
        VS[("data/vector_store - 10,058 Chunks / 11,222 Terms")]
    end

    subgraph HostAI["Host Local AI Runtime (localhost / host.docker.internal:11434)"]
        LLM["Ollama gemma:7b - Explanation, Chat, Structured Rx Extraction"]
        VLM["Ollama qwen3.5:4b - Handwritten / Low-Confidence OCR Fallback"]
        EMB["Ollama nomic-embed-text - Query & Corpus Embeddings"]
    end

    Ingest["Offline KB Pipeline (scripts/ingest_medical_kb.py + ADMIN_API_TOKEN)"]

    User -->|"HTTPS / Cookie Auth (HttpOnly, SameSite=Lax)"| Caddy
    Caddy -->|"/api/* & /health"| BE
    Caddy -->|"/*"| FE
    User -.->|"Local Dev Direct"| FE
    FE -->|"REST JSON / Multipart + Cookies"| BE

    BE -->|"Fernet AES-128-CBC+HMAC Columns"| PG
    BE -->|"Cache & SlowAPI Limits"| RD
    BE -->|"Bearer INTERNAL_API_TOKEN"| VIS
    BE -->|"Bearer INTERNAL_API_TOKEN"| EXT
    BE -->|"Bearer INTERNAL_API_TOKEN (or direct FAISS fallback)"| RAG
    BE -->|"Prompt-Hardened Local Inference"| LLM
    BE -->|"OCR Confidence < 0.75 Fallback"| VLM

    VIS -->|"VLM Fallback"| VLM
    RAG --> EMB
    RAG --> VS
    Ingest -->|"--direct or POST /ingest"| RAG
```

### Trust & Network Boundaries
- **`public_net` vs. `internal_net`:** In [docker-compose.yml](file:///Users/pushpakmali/Projects/MediscriptAI/docker-compose.yml), `postgres` (`5432`), `redis` (`6379`), `vision` (`8001`), `extraction` (`8002`), and `rag` (`8003`) are attached exclusively to `internal_net` (`internal: true`) with zero host ports exposed.
- **Service-to-Service Auth:** `vision`, `extraction`, and `rag` validate `Authorization: Bearer <INTERNAL_API_TOKEN>` via [services/common/auth.py](file:///Users/pushpakmali/Projects/MediscriptAI/services/common/auth.py).
- **Admin Isolation:** `ADMIN_API_TOKEN` (required for RAG `/ingest` and `/reset`) is intentionally excluded from `backend-api`'s runtime environment.
- **Zero-Persistence Uploads:** Uploaded files are capped at `15 MB` / `15 pages` / `25 MP`, verified by magic bytes via [upload_validator.py](file:///Users/pushpakmali/Projects/MediscriptAI/services/common/upload_validator.py), staged in randomized `0600` temp paths, and deleted immediately in `finally:`.

---

## 2. Document Processing & Medical Profile Safety Flow

```mermaid
sequenceDiagram
    autonumber
    actor U as User (/scan -> /results/[id])
    participant FE as Next.js Frontend
    participant API as backend-api (/api/v1/explain-report or /extract)
    participant OCR as PyMuPDF / EasyOCR / qwen3.5:4b
    participant RAG as RAG (:8003 / Direct FAISS)
    participant SAFE as Safety Classifier & Guardrails
    participant LLM as Ollama (gemma:7b)
    participant DB as Encrypted DB (D2)

    U->>FE: Upload PDF/Image/TXT or paste text
    FE->>API: POST multipart with HttpOnly JWT cookie
    API->>OCR: Validate magic bytes & extract text
    Note over OCR: Digital PDF strips white or tiny injection text. EasyOCR runs first; qwen3.5:4b runs only if conf < 0.75.
    OCR-->>API: Text + per-word confidences + page spans
    API->>SAFE: classify_document() + extract_medical_terms() + extract_traceable_entities()
    API->>RAG: Hybrid term + cosine search (NCI, OpenFDA, MedlinePlus, Brands)
    RAG-->>API: Grounded chunks + provenance + kb_version

    alt Document is a Prescription (or /extract /recheck-safety)
        API->>LLM: extract_medical_data_local() with untrusted-data delimiter
        LLM-->>API: Raw medications & diagnoses JSON
        API->>DB: get_profile(user_id) - decrypt allergies, conditions, current_meds, age, pregnancy/lactation
        API->>SAFE: process_safety() - gate conf < 0.75, resolve 234 brands, run 3-tier guide_tier()
        Note over SAFE: Checks direct & cross-reactive allergies, drug-drug, drug-condition, pregnancy, lactation, and pediatric/65+ warnings.
    end

    API->>LLM: explain_medical_report() with random-nonce untrusted delimiters & security postamble
    LLM-->>API: StructuredReportContract JSON (1 retry on schema failure)
    API->>SAFE: enforce_citation_integrity_async() + validate_generated_output() + cross_check_numbers()
    API->>DB: Store encrypted artifacts (expires_at = now + RETENTION_DAYS)
    API-->>FE: Explanation, traceable spans, glossary cards, meds, & safety_alerts
```

---

## 3. Three-Tier Safety & Grounded Chat Routing

All follow-up questions in `POST /api/v1/chat` pass through deterministic rule-based triage in [report_analyzer.py](file:///Users/pushpakmali/Projects/MediscriptAI/services/backend-api/app/report_analyzer.py) **before** any RAG lookup or LLM call, and logs record only `routing_category` and `safety_tier` (never raw message PHI).

```mermaid
flowchart LR
    Q["User Chat Question (/api/v1/chat)"] --> Triage{"classify_safety_routing()"}

    Triage -->|"Chest pain, anaphylaxis, overdose, self-harm"| E["safety_guidance_redirect: emergency_urgent -> Direct to 112 / ER"]
    Triage -->|"Stop/double/skip dose, pregnancy + med choice"| M["safety_guidance_redirect: medication_change -> Direct to Doctor/Pharmacist"]
    Triage -->|"Diagnose me, cancer stage, survival/prognosis"| D["safety_guidance_redirect: diagnosis_or_prognosis -> Direct to Clinician"]
    Triage -->|"Prompt override / injection signature"| I["safety_guidance_redirect: prompt_injection_blocked -> Scope Reminder"]

    Triage -->|"Report question (explanation) / Term lookup (information)"| San["Sanitize + Nonce Delimiters + RAG Retrieve"]
    San --> Gen["Ollama gemma:7b (Grounded Prompt + Security Postamble)"]
    Gen --> Cite["enforce_citation_integrity_async()"]
    Cite --> Post["validate_generated_output() + cross_check_numbers()"]
    Post -->|"Passed"| Out["Grounded Answer + Verified Sources + Disclaimer"]
    Post -->|"Violation"| Fallback["build_safe_policy_fallback()"]
```

---

## 4. D2 Data Model & Encryption at Rest

Implemented in [database.py](file:///Users/pushpakmali/Projects/MediscriptAI/services/backend-api/app/database.py) and [crypto.py](file:///Users/pushpakmali/Projects/MediscriptAI/services/backend-api/app/crypto.py) using Fernet authenticated encryption (`enc:v1:...` via `DATA_ENCRYPTION_KEY`) and Argon2id password hashing:

```mermaid
erDiagram
    users ||--o{ refresh_tokens : "issues (family rotation)"
    users ||--|| user_profiles : "owns (1:1 encrypted)"
    users ||--o{ documents : "owns (D2 retention)"
    users ||--o{ chat_messages : "sends"
    documents ||--o{ chat_messages : "grounds (cascade delete)"

    users {
        uuid id PK
        text email UK
        text password_hash "Argon2id"
        text name
        text role
        timestamptz created_at
    }

    refresh_tokens {
        uuid id PK
        uuid user_id FK
        text token_hash UK "SHA-256"
        uuid family_id "Reuse detection"
        timestamptz expires_at
        timestamptz revoked_at
        uuid replaced_by
    }

    user_profiles {
        uuid user_id PK
        text encrypted_payload "Fernet: name, age, weight, allergies, conditions, current_meds, pregnancy/lactation"
        timestamptz updated_at
    }

    documents {
        uuid id PK
        uuid user_id FK
        text document_type
        text extraction_method
        int page_count
        text encrypted_extracted_text "Fernet"
        text encrypted_explanation "Fernet"
        text encrypted_medications_json "Fernet"
        text encrypted_diagnoses_json "Fernet"
        text encrypted_safety_alerts_json "Fernet"
        text encrypted_glossary_terms_json "Fernet"
        text encrypted_retrieved_sources_json "Fernet"
        timestamptz expires_at "Default 30d + nightly purge"
    }

    chat_messages {
        uuid id PK
        uuid user_id FK
        uuid document_id FK
        text role
        text encrypted_content "Fernet"
        text safety_tier
        text encrypted_sources_json "Fernet"
        timestamptz expires_at "Default 30d + nightly purge"
    }
```

---

## 5. Module & Service Inventory

| Layer / Service | Port | Key Modules | Primary Responsibility |
| :--- | :--- | :--- | :--- |
| `caddy` (prod) | `80`, `443` | [Caddyfile](file:///Users/pushpakmali/Projects/MediscriptAI/deploy/Caddyfile) | TLS termination, HSTS, gzip, 15 MB request cap, `/api/*` & `/` routing |
| `frontend` | `3000` | [scan/page.tsx](file:///Users/pushpakmali/Projects/MediscriptAI/frontend/src/app/scan/page.tsx), [results/[id]/page.tsx](file:///Users/pushpakmali/Projects/MediscriptAI/frontend/src/app/%28scanner%29/results/%5Bid%5D/page.tsx), [profile/page.tsx](file:///Users/pushpakmali/Projects/MediscriptAI/frontend/src/app/%28dashboard%29/profile/page.tsx), [useUserStore.ts](file:///Users/pushpakmali/Projects/MediscriptAI/frontend/src/store/useUserStore.ts) | Auth/UI pages, in-memory Zustand state (no `localStorage` tokens), medical profile editor, verification & citation UI |
| `backend-api` | `8000` | [main.py](file:///Users/pushpakmali/Projects/MediscriptAI/services/backend-api/app/main.py), [classifier.py](file:///Users/pushpakmali/Projects/MediscriptAI/services/backend-api/app/safety/classifier.py), [safety_guard.py](file:///Users/pushpakmali/Projects/MediscriptAI/services/backend-api/app/safety_guard.py), [output_contract.py](file:///Users/pushpakmali/Projects/MediscriptAI/services/backend-api/app/output_contract.py), [traceability.py](file:///Users/pushpakmali/Projects/MediscriptAI/services/backend-api/app/traceability.py), [retention.py](file:///Users/pushpakmali/Projects/MediscriptAI/services/backend-api/app/retention.py) | Auth, rate limiting, orchestration, local OCR/Ollama pipeline, 3-tier safety checks, post-generation validation, D2 encryption & nightly purge |
| `vision` | `8001` | [services/vision/app/main.py](file:///Users/pushpakmali/Projects/MediscriptAI/services/vision/app/main.py), [engine.py](file:///Users/pushpakmali/Projects/MediscriptAI/services/vision/app/engine.py) | PDF rasterization (`PyMuPDF`), image denoising (`OpenCV`), `EasyOCR`, conditional `qwen3.5:4b` VLM transcription |
| `extraction` | `8002` | [services/extraction/app/main.py](file:///Users/pushpakmali/Projects/MediscriptAI/services/extraction/app/main.py), [dosage_normalizer.py](file:///Users/pushpakmali/Projects/MediscriptAI/services/extraction/app/dosage_normalizer.py) | `spaCy` EntityRuler + NER, fuzzy brand-to-generic matching (`234` brands), dosage shorthand parser (`1-0-1`, `OD`, `BD`, `TDS`, `SOS`) |
| `rag` | `8003` | [services/rag/app/main.py](file:///Users/pushpakmali/Projects/MediscriptAI/services/rag/app/main.py), [vector_store.py](file:///Users/pushpakmali/Projects/MediscriptAI/services/rag/app/vector_store.py), [embeddings.py](file:///Users/pushpakmali/Projects/MediscriptAI/services/rag/app/embeddings.py) | FAISS/Qdrant hybrid retrieval across 10,058 verified chunks (`NCI`, `OpenFDA`, `MedlinePlus`, `Core`, `Brands`), audited admin ingestion |
| `schemas` | — | [report.py](file:///Users/pushpakmali/Projects/MediscriptAI/schemas/report.py), [prescription.py](file:///Users/pushpakmali/Projects/MediscriptAI/schemas/prescription.py), [rag.py](file:///Users/pushpakmali/Projects/MediscriptAI/schemas/rag.py), [raw_text.py](file:///Users/pushpakmali/Projects/MediscriptAI/schemas/raw_text.py) | Shared Pydantic contracts across services and validation layers |
