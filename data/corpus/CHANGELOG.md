# Medical Knowledge Base Changelog

All knowledge base (`kb_version`) releases must be reviewed against [`SOURCES.yaml`](./SOURCES.yaml) diffs and ingestion audit logs before promotion.

Format: `<kb_version>` (`YYYYMMDDTHHMMSSZ-<content_hash12>`) — status, sources included, chunk delta, and reviewer.

## Unreleased / Phase 3 Controls
- Enforced strict `SOURCES.yaml` licence + SHA-256 verification before ingestion; unclear/proprietary sources (`cims_india_monographs`, `ddinter_academic_dataset`) explicitly skipped.
- Added staged deterministic pipeline (`fetch -> parse -> validate -> normalize -> deduplicate -> chunk -> embed -> write`), dry-run domain diffs, resumable checkpoints, atomic index swaps, and admin `audit_log.jsonl`.

## Baseline Snapshot (`20251207T144200Z-baseline10058`)
- **Reviewed by**: `pushpakmali`
- **Included approved sources** (`10,058` raw records total):
  - `nci_cancer_terms`: `9,416` records (`oncology_pathology`) — US Govt Public Domain
  - `openfda`: `423` records (`medication`) — CC0-1.0
  - `regional_brand_mapping`: `143` records (`medication`) — Project-curated CC0-1.0 (`regional_brands_glossary.json`)
  - `medlineplus`: `52` records (`oncology_pathology` / `lab_test` / `general_medical`) — NLM Public Domain
  - `core_medical_glossary`: `24` records (`shorthand` / `lab_test` / `oncology_pathology`) — Project-curated CC0-1.0
- **Skipped sources**:
  - `cims_india_monographs`: Proprietary MIMS/CIMS terms; not ingested.
  - `ddinter_academic_dataset`: Unclear local/product redistribution licence; not ingested.
- **Embedding model**: `nomic-embed-text` (`768` dimensions, FAISS `IndexFlatIP` cosine similarity).
