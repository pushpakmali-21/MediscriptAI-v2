#!/usr/bin/env python3
"""
Phase 3 Trustworthy RAG Ingestion Pipeline (`scripts/ingest_medical_kb.py`).

Explicit pipeline stages:
  1. fetch / load SOURCES.yaml & verify licences + SHA-256 checksums
  2. parse source records (JSON / CSV / Markdown / TXT)
  3. validate (required fields, English text sanity, length bounds, non-empty plain_summary)
  4. normalize (aliases, clinical abbreviations, canonical domain)
  5. deduplicate (exact term+domain+section key + near-duplicate text hash / SimHash)
  6. chunk with full provenance metadata (`domain`, `term`, `aliases`, `source_id`,
     `publisher`, `source_title`, `source_url`, `source_version`, `retrieved_at`,
     `chunk_id`, `kb_version`)
  7. embed & write atomically via RAG service HTTP `/ingest` (with ADMIN_API_TOKEN)
     or `--direct` local `FaissVectorStore`

Supports `--dry-run`, `--resume` checkpointing, idempotent re-runs, and `--reset`.

Usage:
  .venv/bin/python3 scripts/ingest_medical_kb.py --dry-run
  .venv/bin/python3 scripts/ingest_medical_kb.py --direct
  .venv/bin/python3 scripts/ingest_medical_kb.py --direct --resume
  .venv/bin/python3 scripts/ingest_medical_kb.py --direct --reset
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from services.common.auth import get_admin_api_token

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("ingest_medical_kb")

DEFAULT_CORPUS_DIR = REPO_ROOT / "data" / "corpus"
DEFAULT_SOURCES_FILE = DEFAULT_CORPUS_DIR / "SOURCES.yaml"
DEFAULT_STORE_DIR = REPO_ROOT / "data" / "vector_store"

REQUIRED_SOURCE_REGISTRY_FIELDS = (
    "id",
    "publisher",
    "title",
    "url",
    "retrieved_at",
    "version_or_edition",
    "licence",
    "terms_url",
    "sha256",
    "reviewed_by",
    "status",
)

DOMAIN_ALIASES: dict[str, str] = {
    "pathology": "oncology_pathology",
    "oncology": "oncology_pathology",
    "oncology_pathology": "oncology_pathology",
    "lab": "lab_test",
    "labs": "lab_test",
    "lab_test": "lab_test",
    "radiology": "radiology",
    "imaging": "radiology",
    "medication": "medication",
    "drug": "medication",
    "drugs": "medication",
    "shorthand": "shorthand",
    "prescription_shorthand": "shorthand",
    "general": "general_medical",
    "general_medical": "general_medical",
}

CLINICAL_ABBREVIATIONS: dict[str, list[str]] = {
    "rx": ["prescription", "recipe", "take"],
    "od": ["once daily", "one time a day"],
    "bd": ["twice daily", "bid", "two times a day"],
    "bid": ["twice daily", "bd"],
    "tds": ["three times daily", "tid"],
    "tid": ["three times daily", "tds"],
    "qid": ["four times daily"],
    "sos": ["if needed", "as needed", "prn"],
    "prn": ["as needed", "sos"],
    "hs": ["at bedtime", "hora somni"],
    "ac": ["before meals"],
    "pc": ["after meals"],
    "po": ["by mouth", "orally"],
    "iv": ["intravenous"],
    "im": ["intramuscular"],
    "sc": ["subcutaneous"],
    "tab": ["tablet"],
    "cap": ["capsule"],
    "syp": ["syrup"],
    "inj": ["injection"],
    "cbc": ["complete blood count", "hemogram"],
    "lft": ["liver function test"],
    "rft": ["renal function test", "kidney function test"],
    "kft": ["kidney function test", "renal function test"],
    "hba1c": ["glycated hemoglobin", "a1c"],
    "usg": ["ultrasound", "ultrasonography", "sonography"],
    "mri": ["magnetic resonance imaging"],
    "ct": ["computed tomography", "ct scan"],
    "hpe": ["histopathological examination", "histopathology"],
    "fnac": ["fine needle aspiration cytology", "fna"],
    "ihc": ["immunohistochemistry"],
    "tnm": ["tumor node metastasis staging"],
    "biopsy": ["tissue biopsy"],
}

ALLOWED_LICENCE_KEYWORDS = (
    "public domain",
    "cc0",
    "cc-by",
    "cc by",
    "mit",
    "apache",
    "bsd",
    "open government",
    "project-curated",
    "copyright-permitted reuse",
)

DISALLOWED_LICENCE_KEYWORDS = (
    "proprietary",
    "unclear",
    "all rights reserved",
    "non-commercial",
    "no redistribution",
)


@dataclass
class SkippedSource:
    source_id: str
    reason: str


@dataclass
class PipelineStats:
    approved_sources: list[str] = field(default_factory=list)
    skipped_sources: list[SkippedSource] = field(default_factory=list)
    parsed_count: int = 0
    rejected_count: int = 0
    rejection_reasons: Counter[str] = field(default_factory=Counter)
    exact_term_dedup_count: int = 0
    near_dup_dedup_count: int = 0
    chunk_count: int = 0
    domain_counts: Counter[str] = field(default_factory=Counter)
    added_ids: list[str] = field(default_factory=list)
    unchanged_ids: list[str] = field(default_factory=list)
    removed_ids: list[str] = field(default_factory=list)
    kb_version: str = ""
    kb_content_hash: str = ""


def compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_licence_approved(entry: dict[str, Any]) -> tuple[bool, str]:
    status = str(entry.get("status") or "").strip().lower()
    if status != "approved":
        reason = str(
            entry.get("skip_reason") or f"source status is '{status or 'missing'}'"
        )
        return False, reason

    if not bool(entry.get("allow_local_redistribution")):
        return False, "allow_local_redistribution is not true"

    licence = str(entry.get("licence") or "").strip()
    if not licence:
        return False, "licence is missing or empty"

    lowered = licence.lower()
    if any(bad in lowered for bad in DISALLOWED_LICENCE_KEYWORDS):
        return False, f"disallowed/unclear licence: {licence}"
    if not any(ok in lowered for ok in ALLOWED_LICENCE_KEYWORDS):
        return False, f"unrecognized licence for local redistribution: {licence}"

    return True, "ok"


def fetch_and_load_sources(
    sources_file: Path,
    corpus_dir: Path,
    *,
    verify_sha256: bool = True,
    refresh_remote: bool = False,
) -> tuple[list[dict[str, Any]], list[SkippedSource]]:
    """
    Stage 1 (Fetch + Source Governance):
    Load SOURCES.yaml, validate registry schema & licence terms, verify file SHA-256,
    and explicitly skip unapproved, unclear-licence, or unregistered sources.
    """
    if refresh_remote:
        from scripts.fetch_medical_corpus import main as fetch_corpus_main

        logger.info("Refreshing upstream corpora before registry verification...")
        fetch_corpus_main()

    if not sources_file.is_file():
        raise FileNotFoundError(f"Source registry not found: {sources_file}")

    raw = yaml.safe_load(sources_file.read_text(encoding="utf-8")) or {}
    entries = raw.get("sources") or []
    approved: list[dict[str, Any]] = []
    skipped: list[SkippedSource] = []
    registered_files: set[str] = set()

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        source_id = str(entry.get("id") or "unknown")
        file_rel = entry.get("file")
        if file_rel:
            registered_files.add(str(file_rel))

        missing_fields = [f for f in REQUIRED_SOURCE_REGISTRY_FIELDS if f not in entry]
        if missing_fields:
            skipped.append(
                SkippedSource(
                    source_id,
                    f"missing required SOURCES.yaml fields: {', '.join(missing_fields)}",
                )
            )
            continue

        licence_ok, licence_reason = _is_licence_approved(entry)
        if not licence_ok:
            skipped.append(SkippedSource(source_id, licence_reason))
            continue

        if not file_rel:
            skipped.append(SkippedSource(source_id, "no local corpus file specified"))
            continue

        file_path = corpus_dir / str(file_rel)
        if not file_path.is_file():
            skipped.append(SkippedSource(source_id, f"corpus file missing: {file_rel}"))
            continue

        actual_sha = compute_file_sha256(file_path)
        expected_sha = str(entry.get("sha256") or "").strip().lower()
        if verify_sha256 and expected_sha and actual_sha.lower() != expected_sha:
            skipped.append(
                SkippedSource(
                    source_id,
                    f"sha256 mismatch for {file_rel}: expected {expected_sha[:12]}, got {actual_sha[:12]}",
                )
            )
            continue

        enriched = dict(entry)
        enriched["_resolved_path"] = str(file_path)
        enriched["_actual_sha256"] = actual_sha
        approved.append(enriched)

    # Reject/skip unregistered files present in data/corpus/
    for candidate in sorted(corpus_dir.iterdir()):
        if not candidate.is_file():
            continue
        if candidate.name in {
            "SOURCES.yaml",
            "CHANGELOG.md",
            "EXPANSION_TODO.md",
            ".DS_Store",
        }:
            continue
        if candidate.suffix.lower() not in {".json", ".csv", ".md", ".txt"}:
            continue
        if candidate.name not in registered_files:
            skipped.append(
                SkippedSource(
                    candidate.name,
                    "unregistered file not present in SOURCES.yaml (licence unknown)",
                )
            )

    return approved, skipped


def _extract_plain_summary(item: dict[str, Any]) -> str:
    for key in ("plain_summary", "text", "summary", "definition", "content"):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def parse_source_file(
    source_entry: dict[str, Any], file_path: Path | None = None
) -> list[dict[str, Any]]:
    """Stage 2 (Parse): parse approved corpus JSON/CSV/MD/TXT into uniform records."""
    path = file_path or Path(source_entry["_resolved_path"])
    source_id = str(source_entry["id"])
    defaults = {
        "source_id": source_id,
        "source": source_id,
        "publisher": str(source_entry.get("publisher") or ""),
        "source_title": str(source_entry.get("title") or source_id),
        "source_url": str(source_entry.get("url") or ""),
        "source_version": str(source_entry.get("version_or_edition") or ""),
        "retrieved_at": str(source_entry.get("retrieved_at") or ""),
        "licence": str(source_entry.get("licence") or ""),
    }

    suffix = path.suffix.lower()
    raw_items: list[dict[str, Any]] = []

    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("records") or data.get("chunks") or [data]
        if isinstance(data, list):
            for idx, item in enumerate(data):
                if isinstance(item, dict):
                    merged = dict(item)
                    merged.setdefault("id", f"{source_id}:{idx}")
                    raw_items.append(merged)
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                brand = (row.get("brand_name") or row.get("term") or "").strip()
                generic = (row.get("generic_name") or "").strip()
                notes = (row.get("notes") or row.get("text") or "").strip()
                text = (
                    row.get("plain_summary")
                    or row.get("text")
                    or f"{brand} is a brand containing {generic}. {notes}".strip()
                )
                raw_items.append(
                    {
                        "id": row.get("id") or f"{source_id}:{idx}",
                        "term": brand or generic,
                        "aliases": [a for a in (generic,) if a],
                        "domain": row.get("domain") or "medication",
                        "plain_summary": text,
                    }
                )
    elif suffix in {".md", ".txt"}:
        content = path.read_text(encoding="utf-8")
        paragraphs = [p.strip() for p in content.split("\n\n") if len(p.strip()) >= 20]
        for idx, para in enumerate(paragraphs):
            first_line = para.splitlines()[0].lstrip("# ").strip()
            raw_items.append(
                {
                    "id": f"{source_id}:{idx}",
                    "term": first_line[:80] or f"{source_id}-{idx}",
                    "domain": "general_medical",
                    "plain_summary": para,
                }
            )

    parsed: list[dict[str, Any]] = []
    for item in raw_items:
        rec = dict(defaults)
        for key in (
            "id",
            "term",
            "aliases",
            "domain",
            "source_title",
            "source_url",
            "source_version",
            "retrieved_at",
            "publisher",
            "metadata",
        ):
            val = item.get(key)
            if val not in (None, ""):
                rec[key] = val
        rec["plain_summary"] = _extract_plain_summary(item)
        # Ensure source_url is never empty if registry provides one
        if not str(rec.get("source_url") or "").strip():
            rec["source_url"] = defaults["source_url"]
        parsed.append(rec)

    return parsed


def validate_record(
    record: dict[str, Any],
    *,
    min_length: int = 15,
    max_length: int = 16000,
) -> tuple[bool, str]:
    """
    Stage 3 (Validate): enforce required fields, non-empty plain_summary,
    English/ASCII text plausibility, and character length bounds.
    """
    term = str(record.get("term") or "").strip()
    if not term:
        return False, "missing_term"

    domain = str(record.get("domain") or "").strip()
    if not domain:
        return False, "missing_domain"

    summary = str(record.get("plain_summary") or record.get("text") or "").strip()
    if not summary:
        return False, "empty_plain_summary"

    if len(summary) < min_length:
        return False, "below_min_length"
    if len(summary) > max_length:
        return False, "above_max_length"

    # Reject binary/control garbage or non-English bulk text
    if any(ord(ch) < 32 and ch not in "\n\r\t" for ch in summary):
        return False, "control_characters"

    alpha_chars = sum(1 for ch in summary if ch.isalpha())
    if alpha_chars < 5:
        return False, "insufficient_alphabetic_text"

    ascii_printable = sum(1 for ch in summary if 32 <= ord(ch) <= 126 or ch in "\n\r\t")
    if ascii_printable / len(summary) < 0.85:
        return False, "unsupported_language_or_encoding"

    return True, "ok"


def normalize_record(record: dict[str, Any]) -> dict[str, Any]:
    """
    Stage 4 (Normalize): canonicalize domain, whitespace, and clinical aliases/abbreviations.
    """
    norm = dict(record)
    raw_domain = str(norm.get("domain") or "general_medical").strip().lower()
    norm["domain"] = DOMAIN_ALIASES.get(raw_domain, raw_domain)

    term = re.sub(r"\s+", " ", str(norm.get("term") or "")).strip()
    norm["term"] = term

    summary = re.sub(
        r"\s+",
        " ",
        str(norm.get("plain_summary") or norm.get("text") or ""),
    ).strip()
    norm["plain_summary"] = summary
    norm["text"] = summary

    raw_aliases = norm.get("aliases") or []
    alias_list: list[str] = []
    if isinstance(raw_aliases, str):
        raw_aliases = [raw_aliases]
    for item in raw_aliases:
        cleaned = re.sub(r"\s+", " ", str(item or "")).strip()
        if cleaned:
            alias_list.append(cleaned)

    # Expand known clinical abbreviations present as the term or within aliases
    candidate_tokens = [term, *alias_list]
    for token in candidate_tokens:
        key = re.sub(r"[^a-z0-9]+", "", token.lower())
        if key in CLINICAL_ABBREVIATIONS:
            alias_list.extend(CLINICAL_ABBREVIATIONS[key])
        else:
            # Also look up reverse canonical abbreviation matches
            for abbr, expansions in CLINICAL_ABBREVIATIONS.items():
                if token.lower() in [e.lower() for e in expansions]:
                    alias_list.append(abbr.upper())

    seen_alias_cf: set[str] = {term.casefold()}
    deduped_aliases: list[str] = []
    for alias in alias_list:
        cf = alias.casefold()
        if cf and cf not in seen_alias_cf:
            seen_alias_cf.add(cf)
            deduped_aliases.append(alias)
    norm["aliases"] = deduped_aliases
    return norm


def _normalized_text_for_hash(text: str) -> str:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return " ".join(tokens)


def _text_sha256(text: str) -> str:
    return hashlib.sha256(_normalized_text_for_hash(text).encode("utf-8")).hexdigest()


def _simhash64(text: str) -> int:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if not tokens:
        return 0
    shingles = (
        [" ".join(tokens[i : i + 3]) for i in range(max(1, len(tokens) - 2))]
        if len(tokens) >= 3
        else tokens
    )
    bits = [0] * 64
    for shingle in shingles:
        h = int.from_bytes(
            hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "big"
        )
        for bit in range(64):
            bits[bit] += 1 if (h >> bit) & 1 else -1
    out = 0
    for bit, weight in enumerate(bits):
        if weight > 0:
            out |= 1 << bit
    return out


def _hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _token_shingles(text: str, k: int = 4) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if len(tokens) < k:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def _jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def deduplicate_records(
    records: list[dict[str, Any]],
    *,
    near_dup_max_hamming: int = 3,
    near_dup_min_jaccard: float = 0.85,
) -> tuple[list[dict[str, Any]], int, int]:
    """
    Stage 5 (Deduplicate): remove exact `(source_id, domain, term, section)` duplicates
    (merging aliases) and near-duplicate texts via canonical text SHA-256 + 64-bit SimHash
    confirmed by 4-gram Jaccard >= `near_dup_min_jaccard`.
    """
    kept: list[dict[str, Any]] = []
    term_key_to_idx: dict[tuple[str, str, str, str], int] = {}
    seen_text_hashes: dict[str, int] = {}
    domain_simhashes: dict[str, list[tuple[int, int, set[str]]]] = {}

    exact_dups = 0
    near_dups = 0

    for rec in records:
        source_id = str(rec.get("source_id") or "").strip().lower()
        domain = str(rec.get("domain") or "general_medical").strip().lower()
        term_cf = re.sub(r"\s+", " ", str(rec.get("term") or "").strip().casefold())
        extra_meta = rec.get("metadata") or {}
        section = str(extra_meta.get("section") or "").strip().casefold()
        term_key = (source_id, domain, term_cf, section)

        if term_key in term_key_to_idx:
            exact_dups += 1
            canon = kept[term_key_to_idx[term_key]]
            existing_cf = {a.casefold() for a in canon.get("aliases", [])}
            existing_cf.add(str(canon.get("term") or "").casefold())
            for alias in rec.get("aliases") or []:
                if alias.casefold() not in existing_cf:
                    canon.setdefault("aliases", []).append(alias)
                    existing_cf.add(alias.casefold())
            continue

        summary = str(rec.get("plain_summary") or rec.get("text") or "")
        txt_hash = _text_sha256(summary)
        if txt_hash in seen_text_hashes:
            near_dups += 1
            continue

        sh = _simhash64(summary)
        shingles = _token_shingles(summary) if len(summary) >= 80 else set()
        is_near_dup = False
        if shingles:
            for prev_sh, _pos, prev_shingles in domain_simhashes.get(domain, []):
                if (
                    _hamming_distance(sh, prev_sh) <= near_dup_max_hamming
                    and _jaccard_similarity(shingles, prev_shingles)
                    >= near_dup_min_jaccard
                ):
                    is_near_dup = True
                    break
        if is_near_dup:
            near_dups += 1
            continue

        pos = len(kept)
        kept.append(dict(rec))
        term_key_to_idx[term_key] = pos
        seen_text_hashes[txt_hash] = pos
        if shingles:
            domain_simhashes.setdefault(domain, []).append((sh, pos, shingles))

    return kept, exact_dups, near_dups


def _split_long_text(text: str, max_chars: int = 1800) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    parts: list[str] = []
    current = ""
    for sent in sentences:
        if not current:
            current = sent
        elif len(current) + 1 + len(sent) <= max_chars:
            current = f"{current} {sent}"
        else:
            parts.append(current.strip())
            current = sent
    if current.strip():
        parts.append(current.strip())
    return parts or [text[:max_chars]]


def chunk_records(
    records: list[dict[str, Any]],
    *,
    kb_version: str | None = None,
    max_chunk_chars: int = 3000,
) -> tuple[list[dict[str, Any]], str, str]:
    """
    Stage 6 (Chunk with Provenance + Versioning):
    Produce chunks containing all required metadata and deterministic `kb_version`.
    Returns `(chunks, kb_version, kb_content_hash)`.
    """
    raw_chunks: list[dict[str, Any]] = []
    for rec in records:
        base_id = str(rec.get("id") or "").strip()
        if not base_id:
            slug = re.sub(r"[^a-z0-9]+", "-", str(rec["term"]).lower()).strip("-")
            base_id = f"{rec['source_id']}:{slug[:40]}"

        parts = _split_long_text(rec["plain_summary"], max_chars=max_chunk_chars)
        extra_meta = dict(rec.get("metadata") or {})
        for part_idx, part_text in enumerate(parts):
            chunk_id = base_id if len(parts) == 1 else f"{base_id}#part{part_idx + 1}"
            content_hash = hashlib.sha256(
                f"{chunk_id}|{part_text}".encode()
            ).hexdigest()[:16]
            metadata: dict[str, Any] = {
                "chunk_id": chunk_id,
                "domain": rec["domain"],
                "term": rec["term"],
                "aliases": list(rec.get("aliases") or []),
                "plain_summary": part_text,
                "source": rec.get("source") or rec["source_id"],
                "source_id": rec["source_id"],
                "publisher": rec.get("publisher") or "",
                "source_title": rec.get("source_title") or rec["source_id"],
                "source_url": rec.get("source_url") or "",
                "source_version": rec.get("source_version") or "",
                "retrieved_at": rec.get("retrieved_at") or "",
                "content_hash": content_hash,
            }
            for opt_key in ("section", "generic_name", "brand_names"):
                if opt_key in extra_meta and extra_meta[opt_key] not in (None, ""):
                    metadata[opt_key] = extra_meta[opt_key]
            raw_chunks.append(
                {
                    "id": chunk_id,
                    "text": part_text,
                    "metadata": metadata,
                }
            )

    kb_content_hash = compute_kb_content_hash(raw_chunks)
    resolved_version = kb_version or build_kb_version(kb_content_hash)
    for chunk in raw_chunks:
        chunk["metadata"]["kb_version"] = resolved_version

    return raw_chunks, resolved_version, kb_content_hash


def compute_kb_content_hash(chunks: list[dict[str, Any]]) -> str:
    """Compute a deterministic SHA-256 content hash over sorted `(chunk_id, text)`."""
    digest = hashlib.sha256()
    canonical_pairs = sorted((str(c["id"]), str(c["text"])) for c in chunks)
    for cid, text in canonical_pairs:
        digest.update(cid.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(text.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def build_kb_version(content_hash: str, timestamp: datetime | None = None) -> str:
    ts = (timestamp or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    return f"{ts}-{content_hash[:12]}"


def _load_existing_snapshot(
    store_dir: Path,
) -> tuple[dict[str, dict[str, Any]], str | None, str | None]:
    meta_file = store_dir / "chunks.json"
    if not meta_file.is_file():
        return {}, None, None
    try:
        payload = json.loads(meta_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.debug("Ignoring unreadable store snapshot %s: %s", meta_file, exc)
        return {}, None, None
    existing: dict[str, dict[str, Any]] = {}
    for chunk in payload.get("chunks") or []:
        cid = str(chunk.get("id") or "")
        if cid:
            existing[cid] = chunk
    return existing, payload.get("kb_version"), payload.get("kb_content_hash")


def _load_checkpoint(checkpoint_path: Path, expected_hash: str) -> set[str]:
    if not checkpoint_path.is_file():
        return set()
    try:
        data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.debug("Ignoring unreadable checkpoint %s: %s", checkpoint_path, exc)
        return set()
    if data.get("kb_content_hash") != expected_hash:
        return set()
    return {str(cid) for cid in (data.get("completed_ids") or [])}


def _save_checkpoint(
    checkpoint_path: Path, kb_content_hash: str, completed_ids: set[str]
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = checkpoint_path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            {
                "kb_content_hash": kb_content_hash,
                "completed_ids": sorted(completed_ids),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    tmp.replace(checkpoint_path)


def prepare_pipeline_chunks(
    *,
    sources_file: Path = DEFAULT_SOURCES_FILE,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    verify_sha256: bool = True,
    refresh_remote: bool = False,
    kb_version: str | None = None,
) -> tuple[list[dict[str, Any]], PipelineStats]:
    """Run stages 1 through 6 and return `(chunks, stats)`."""
    stats = PipelineStats()
    approved_sources, skipped_sources = fetch_and_load_sources(
        sources_file,
        corpus_dir,
        verify_sha256=verify_sha256,
        refresh_remote=refresh_remote,
    )
    stats.approved_sources = [str(s["id"]) for s in approved_sources]
    stats.skipped_sources = skipped_sources

    validated_and_normalized: list[dict[str, Any]] = []
    for entry in approved_sources:
        parsed = parse_source_file(entry)
        stats.parsed_count += len(parsed)
        for rec in parsed:
            ok, reason = validate_record(rec)
            if not ok:
                stats.rejected_count += 1
                stats.rejection_reasons[reason] += 1
                continue
            validated_and_normalized.append(normalize_record(rec))

    deduped, exact_dups, near_dups = deduplicate_records(validated_and_normalized)
    stats.exact_term_dedup_count = exact_dups
    stats.near_dup_dedup_count = near_dups

    chunks, resolved_version, content_hash = chunk_records(
        deduped, kb_version=kb_version
    )
    stats.chunk_count = len(chunks)
    stats.kb_version = resolved_version
    stats.kb_content_hash = content_hash
    for chunk in chunks:
        stats.domain_counts[str(chunk["metadata"]["domain"])] += 1

    return chunks, stats


def compute_store_diff(
    chunks: list[dict[str, Any]],
    existing_chunks: dict[str, dict[str, Any]],
    stats: PipelineStats,
) -> None:
    new_ids = {str(c["id"]) for c in chunks}
    old_ids = set(existing_chunks.keys())
    stats.added_ids = sorted(new_ids - old_ids)
    stats.unchanged_ids = sorted(new_ids & old_ids)
    stats.removed_ids = sorted(old_ids - new_ids)


def _ingest_direct(
    chunks: list[dict[str, Any]],
    *,
    store_dir: Path,
    kb_version: str,
    kb_content_hash: str,
    reset: bool,
    batch_size: int,
    resume: bool,
    force: bool,
) -> tuple[int, str | None]:
    from services.rag.app.vector_store import FaissVectorStore

    store = FaissVectorStore(store_path=str(store_dir))
    if reset:
        logger.warning("Resetting local FAISS store before ingestion...")
        store.reset()

    if (
        not reset
        and not force
        and store.kb_content_hash == kb_content_hash
        and len(store.chunks) == len(chunks)
    ):
        logger.info(
            "Local store already up-to-date (kb_version=%s, chunks=%d). Skipping embed.",
            store.kb_version,
            len(store.chunks),
        )
        return 0, store.kb_version

    checkpoint_path = store_dir / ".ingest_checkpoint.json"
    completed_ids = (
        _load_checkpoint(checkpoint_path, kb_content_hash)
        if resume and not reset
        else set()
    )
    pending = [c for c in chunks if str(c["id"]) not in completed_ids]

    total_added = 0
    for i in range(0, len(pending), batch_size):
        batch = pending[i : i + batch_size]
        added = store.ingest(
            batch, kb_version=kb_version, kb_content_hash=kb_content_hash
        )
        total_added += added
        completed_ids.update(str(c["id"]) for c in batch)
        if resume:
            _save_checkpoint(checkpoint_path, kb_content_hash, completed_ids)
        logger.info(
            "Batch %d-%d: added=%d total_chunks=%d",
            i,
            i + len(batch),
            added,
            len(store.chunks),
        )

    if checkpoint_path.exists():
        checkpoint_path.unlink(missing_ok=True)
    return total_added, store.kb_version


def _ingest_http(
    chunks: list[dict[str, Any]],
    *,
    rag_url: str,
    kb_version: str,
    kb_content_hash: str,
    reset: bool,
    batch_size: int,
    resume: bool,
    checkpoint_dir: Path,
    force: bool,
) -> tuple[int, str | None]:
    token = get_admin_api_token()
    if not token:
        raise RuntimeError(
            "ADMIN_API_TOKEN is required to call RAG /stats, /ingest, or /reset."
        )
    headers = {"Authorization": f"Bearer {token}"}
    base_url = rag_url.rstrip("/")

    with httpx.Client(timeout=120.0) as client:
        if reset:
            logger.warning("Requesting RAG store /reset before ingestion...")
            resp = client.post(f"{base_url}/reset", headers=headers)
            resp.raise_for_status()

        stats_resp = client.get(f"{base_url}/stats", headers=headers)
        stats_resp.raise_for_status()
        live_stats = stats_resp.json()

        if (
            not reset
            and not force
            and live_stats.get("kb_content_hash") == kb_content_hash
            and int(live_stats.get("total_chunks") or 0) == len(chunks)
        ):
            logger.info(
                "RAG service already up-to-date (kb_version=%s, chunks=%s).",
                live_stats.get("kb_version"),
                live_stats.get("total_chunks"),
            )
            return 0, live_stats.get("kb_version")

        checkpoint_path = checkpoint_dir / ".ingest_http_checkpoint.json"
        completed_ids = (
            _load_checkpoint(checkpoint_path, kb_content_hash)
            if resume and not reset
            else set()
        )
        pending = [c for c in chunks if str(c["id"]) not in completed_ids]

        total_added = 0
        for i in range(0, len(pending), batch_size):
            batch = pending[i : i + batch_size]
            resp = client.post(
                f"{base_url}/ingest",
                headers=headers,
                json={
                    "chunks": batch,
                    "kb_version": kb_version,
                    "kb_content_hash": kb_content_hash,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            total_added += int(data.get("ingested", 0))
            completed_ids.update(str(c["id"]) for c in batch)
            if resume:
                _save_checkpoint(checkpoint_path, kb_content_hash, completed_ids)
            logger.info(
                "Batch %d-%d: ingested=%s total_chunks=%s",
                i,
                i + len(batch),
                data.get("ingested"),
                data.get("total_chunks"),
            )

        if checkpoint_path.exists():
            checkpoint_path.unlink(missing_ok=True)
        final_stats = client.get(f"{base_url}/stats", headers=headers)
        final_stats.raise_for_status()
        return total_added, final_stats.json().get("kb_version")


def _print_summary(stats: PipelineStats, dry_run: bool, added_live: int = 0) -> None:
    mode = "DRY-RUN" if dry_run else "COMMIT"
    print(f"\n=== Medical KB Ingestion Summary ({mode}) ===")
    print(
        f"Approved sources ({len(stats.approved_sources)}): {', '.join(stats.approved_sources)}"
    )
    for sk in stats.skipped_sources:
        print(f"  [SKIPPED] {sk.source_id}: {sk.reason}")
    print(
        f"Parsed: {stats.parsed_count} | Validation rejected: {stats.rejected_count} | "
        f"Dedup exact={stats.exact_term_dedup_count} near={stats.near_dup_dedup_count} | "
        f"Final chunks: {stats.chunk_count}"
    )
    print(
        f"Candidate kb_version: {stats.kb_version} (hash={stats.kb_content_hash[:12]})"
    )
    print("Per-domain counts:")
    for domain, count in sorted(stats.domain_counts.items()):
        print(f"  - {domain}: {count}")
    print(
        f"Diff vs live store: +{len(stats.added_ids)} added, "
        f"{len(stats.unchanged_ids)} unchanged, -{len(stats.removed_ids)} removed"
    )
    if not dry_run:
        print(f"Live chunks newly embedded/added: {added_live}")


def run_ingestion(
    *,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    sources_file: Path = DEFAULT_SOURCES_FILE,
    store_dir: Path = DEFAULT_STORE_DIR,
    rag_url: str = "http://localhost:8003",
    direct: bool = False,
    dry_run: bool = False,
    reset: bool = False,
    batch_size: int = 64,
    resume: bool = False,
    force: bool = False,
    verify_sha256: bool = True,
    refresh_remote: bool = False,
    kb_version: str | None = None,
    sync_metadata_only: bool = False,
) -> PipelineStats:
    chunks, stats = prepare_pipeline_chunks(
        sources_file=sources_file,
        corpus_dir=corpus_dir,
        verify_sha256=verify_sha256,
        refresh_remote=refresh_remote,
        kb_version=kb_version,
    )
    existing_chunks, existing_ver, _ = _load_existing_snapshot(store_dir)
    compute_store_diff(chunks, existing_chunks, stats)

    if dry_run:
        _print_summary(stats, dry_run=True)
        return stats

    if sync_metadata_only:
        from services.rag.app.vector_store import FaissVectorStore

        store = FaissVectorStore(store_path=str(store_dir))
        by_id = {c["id"]: c["metadata"] for c in chunks}
        updated = store.sync_provenance(
            by_id,
            kb_version=stats.kb_version,
            kb_content_hash=stats.kb_content_hash,
        )
        _print_summary(stats, dry_run=False, added_live=updated)
        return stats

    if direct:
        added_live, _ = _ingest_direct(
            chunks,
            store_dir=store_dir,
            kb_version=stats.kb_version,
            kb_content_hash=stats.kb_content_hash,
            reset=reset,
            batch_size=batch_size,
            resume=resume,
            force=force,
        )
    else:
        added_live, _ = _ingest_http(
            chunks,
            rag_url=rag_url,
            kb_version=stats.kb_version,
            kb_content_hash=stats.kb_content_hash,
            reset=reset,
            batch_size=batch_size,
            resume=resume,
            checkpoint_dir=store_dir,
            force=force,
        )

    _ = existing_ver
    _print_summary(stats, dry_run=False, added_live=added_live)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage-verified ingestion of approved medical KB sources."
    )
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--sources-file", type=Path, default=DEFAULT_SOURCES_FILE)
    parser.add_argument("--store-dir", type=Path, default=DEFAULT_STORE_DIR)
    parser.add_argument(
        "--rag-url",
        default=os.environ.get("RAG_SERVICE_URL", "http://localhost:8003"),
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--skip-hash-check", action="store_true")
    parser.add_argument("--kb-version", default=None)
    parser.add_argument("--sync-metadata-only", action="store_true")
    args = parser.parse_args()

    run_ingestion(
        corpus_dir=args.corpus_dir,
        sources_file=args.sources_file,
        store_dir=args.store_dir,
        rag_url=args.rag_url,
        direct=args.direct,
        dry_run=args.dry_run,
        reset=args.reset,
        batch_size=args.batch_size,
        resume=args.resume,
        force=args.force,
        verify_sha256=not args.skip_hash_check,
        refresh_remote=args.fetch,
        kb_version=args.kb_version,
        sync_metadata_only=args.sync_metadata_only,
    )


if __name__ == "__main__":
    main()
