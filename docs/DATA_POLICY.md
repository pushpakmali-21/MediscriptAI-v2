# MediScript-AI Data Protection, Storage & Retention Policy (D2)

> **Status:** Technical controls implemented; legal review of `/privacy` and `/terms` by qualified counsel is required before any public deployment.

---

## 1. D2 Data Minimization & Storage Policy

MediScript-AI implements the **D2 storage policy**: only user-authorized, extracted educational artifacts and profile metadata are retained for the active retention window; **original uploaded prescription images and PDFs are never stored by default**.

### Stored Data (Encrypted at Rest, Scoped to Authenticated `user_id`)
| Table | Stored Fields | Encryption | Retention |
|---|---|---|---|
| `users` | `id`, `email`, Argon2id `password_hash`, `name`, `role`, `created_at` | Argon2id (`type=ID`, 64 MiB, t=3, p=2) | Until `DELETE /api/v1/me` |
| `refresh_tokens` | `id`, `user_id`, SHA-256 `token_hash`, `family_id`, `expires_at`, `revoked_at` | One-way SHA-256 hash | `REFRESH_TOKEN_EXPIRE_DAYS` (default 7d) + nightly purge |
| `user_profiles` | Name, age, weight, allergies, chronic conditions, current medications, pregnancy flag | Column-level authenticated encryption (`enc:v1:...`) | Until `DELETE /api/v1/me` |
| `documents` | Category, extraction method, page count, extracted text, explanation, medications, diagnoses, safety alerts, glossary terms, citations | Column-level authenticated encryption (`enc:v1:...`) | `RETENTION_DAYS` (default 30d), nightly purge, or `DELETE /api/v1/documents/{id}` |
| `chat_messages` | Role, message content, safety tier, cited sources (linked to `user_id` & optional `document_id`) | Column-level authenticated encryption (`enc:v1:...`) | `RETENTION_DAYS` (default 30d), cascade on doc/user delete, or nightly purge |

### Never Stored (Default Zero-Persistence)
- **Original uploaded files** (`.pdf`, `.png`, `.jpg`, `.txt`): read with a 15 MB stream cap, validated strictly by magic bytes and parser verification (`PyMuPDF` / `Pillow`), written exclusively to an isolated `tempfile.TemporaryDirectory` with randomized UUID filenames (`0600`), and deleted immediately in `finally:` on completion or error.
- **Auth tokens in browser storage**: access and refresh tokens are issued strictly in `HttpOnly; Secure; SameSite=Lax` cookies with refresh rotation and reuse detection. Nothing is written to `localStorage`.
- **PHI in operational logs**: logs contain opaque UUIDs (`user_id`, `document_id`), status codes, page counts, and error codes — never drug names, OCR text, or file bytes.

---

## 2. Encryption Choice (Defense in Depth)

We implement **both** column-level encryption and documented disk-level encryption:
1. **Application-level column encryption (`services/backend-api/app/crypto.py`):**
   - Sensitive profile fields, extracted document text, explanations, structured medications, diagnoses, safety alerts, and chat messages are encrypted using **Fernet authenticated encryption** (AES-128-CBC + HMAC-SHA256) keyed from `DATA_ENCRYPTION_KEY` (env or Docker secret).
   - When `ENV=production`, `backend-api` refuses to start if `DATA_ENCRYPTION_KEY` or `JWT_SECRET_KEY` is missing.
2. **Host / Volume Disk-Level Encryption:**
   - **macOS local development:** Host full-disk encryption via **FileVault (APFS encrypted volume)**.
   - **Linux / VPS server deployment:** Postgres data volume (`postgres_data`) and vector store mounted on a **LUKS / dm-crypt encrypted block volume** (or cloud provider KMS-encrypted volume).

---

## 3. Deletion & Retention Enforcement

- **Per-document deletion:** `DELETE /api/v1/documents/{id}` deletes the document row, cascades its `chat_messages`, clears any Redis/in-memory cache keys (`doc:{id}:*`), and removes any document-tagged RAG entries (`DELETE /documents/{id}`).
- **Full account deletion:** `DELETE /api/v1/me` cascades all `chat_messages`, `documents`, `user_profiles`, `refresh_tokens`, and the `users` record, purges document caches and vector entries, and clears auth cookies.
- **Nightly purge job:** `services/backend-api/app/retention.py` (CLI: `scripts/purge_expired.py`, or automated background loop when `ENABLE_RETENTION_SCHEDULER=true`) deletes records past `expires_at` and cleans up associated cache/vector entries.

---

## 4. Network & Service Isolation

- **Internal Docker network (`internal: true`):** `postgres`, `redis`, `vision`, `extraction`, and `rag` have zero host port mappings in `docker-compose.yml` and are reachable only on `internal_net`.
- **Service-to-service bearer tokens:** `vision`, `extraction`, and `rag` require `Authorization: Bearer <INTERNAL_API_TOKEN>` (32+ random bytes).
- **Admin isolation:** `rag` endpoints `/ingest` and `/reset` require a separate `ADMIN_API_TOKEN` that is **never present** in `backend-api`'s runtime environment. `/reset` returns `404` unless `ENV=development` and `ALLOW_RESET=true`.
- **TLS & Security Headers:** Beyond localhost, `deploy/Caddyfile` (`docker-compose.prod.yml`) terminates TLS, sets HSTS (`max-age=63072000; includeSubDomains; preload`), and caps body size at 15 MB. Next.js sets `Content-Security-Policy` with `frame-ancestors 'none'`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: strict-origin-when-cross-origin`, and `X-Frame-Options: DENY`.

---

## 5. Sample & Evaluation Dataset Governance

Every fixture in `data/samples/` and `eval/` has been audited (`scripts/audit_and_sanitize_samples.py`) to strip residual names, dates, schools, labs, facility letterheads, registration numbers, EXIF metadata, and PDF metadata, and verified free of QR codes. Provenance, licenses, and consent records are tracked in [`data/samples/manifest.json`](../data/samples/manifest.json) and [`eval/manifest.json`](../eval/manifest.json).
