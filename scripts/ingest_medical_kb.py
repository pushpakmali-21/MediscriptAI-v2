"""
Offline Medical Knowledge Base Ingester for MediScript AI.

Reads all structured JSON/CSV/Markdown/TXT medical documents from `data/corpus/`
and indexes them into the local persistent RAG vector store (via HTTP to RAG service
or `--direct` straight to `data/vector_store/` using local Ollama embeddings).

Usage:
  .venv/bin/python3 scripts/ingest_medical_kb.py --direct
  .venv/bin/python3 scripts/ingest_medical_kb.py --direct --reset
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
RAG_API_URL = os.environ.get("RAG_API_URL", "http://localhost:8003")


def _chunk_markdown_or_text(
    path: Path,
    raw_text: str,
    max_chars: int = 1200,
    overlap: int = 150,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    # Split cleanly by paragraphs or markdown headings first
    blocks = re.split(r"\n(?=#{1,3}\s)|\n\s*\n", raw_text.strip())
    buffer = ""
    idx = 0
    for block in blocks:
        clean_block = block.strip()
        if not clean_block:
            continue
        if len(buffer) + len(clean_block) + 2 <= max_chars:
            buffer = f"{buffer}\n\n{clean_block}".strip()
        else:
            if buffer:
                chunks.append(
                    {
                        "id": f"doc:{path.stem}:{idx}",
                        "text": buffer,
                        "metadata": {
                            "domain": "general_medical",
                            "source": "local_corpus_doc",
                            "source_title": path.stem.replace("_", " ").title(),
                            "term": path.stem.replace("_", " "),
                        },
                    }
                )
                idx += 1
                tail = buffer[-overlap:] if overlap > 0 else ""
                buffer = f"{tail}\n\n{clean_block}".strip()
            else:
                # Single block larger than max_chars: slice safely
                for pos in range(0, len(clean_block), max_chars - overlap):
                    piece = clean_block[pos : pos + max_chars].strip()
                    if piece:
                        chunks.append(
                            {
                                "id": f"doc:{path.stem}:{idx}",
                                "text": piece,
                                "metadata": {
                                    "domain": "general_medical",
                                    "source": "local_corpus_doc",
                                    "source_title": path.stem.replace("_", " ").title(),
                                },
                            }
                        )
                        idx += 1
                buffer = ""
    if buffer:
        chunks.append(
            {
                "id": f"doc:{path.stem}:{idx}",
                "text": buffer,
                "metadata": {
                    "domain": "general_medical",
                    "source": "local_corpus_doc",
                    "source_title": path.stem.replace("_", " ").title(),
                },
            }
        )
    return chunks


def _normalize_record(
    record: dict[str, Any], fallback_source: str
) -> dict[str, Any] | None:
    text = str(record.get("text") or "").strip()
    if not text:
        return None

    extra_meta = dict(record.get("metadata") or {})
    for key in ("term", "aliases", "domain", "source", "source_title", "source_url"):
        if key in record and record[key] is not None and key not in extra_meta:
            extra_meta[key] = record[key]

    extra_meta.setdefault("source", fallback_source)
    extra_meta.setdefault("domain", "general_medical")
    return {
        "id": str(record.get("id") or ""),
        "text": text,
        "metadata": extra_meta,
    }


def load_corpus_chunks(corpus_dir: Path) -> list[dict[str, Any]]:
    """Load and normalize all supported corpus files from `data/corpus/`."""
    import json

    if not corpus_dir.exists():
        return []

    all_chunks: list[dict[str, Any]] = []
    for path in sorted(corpus_dir.iterdir()):
        if path.name.startswith(".") or path.is_dir():
            continue

        suffix = path.suffix.lower()
        if suffix == ".json":
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            records = data if isinstance(data, list) else data.get("chunks", [])
            for rec in records:
                if isinstance(rec, dict):
                    norm = _normalize_record(rec, path.stem)
                    if norm:
                        all_chunks.append(norm)
        elif suffix == ".csv":
            with path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row_idx, row in enumerate(reader):
                    term = (row.get("term") or row.get("name") or "").strip()
                    defn = (
                        row.get("definition")
                        or row.get("explanation")
                        or row.get("text")
                        or ""
                    ).strip()
                    if not term and not defn:
                        continue
                    aliases_raw = row.get("aliases") or ""
                    aliases = [a.strip() for a in aliases_raw.split("|") if a.strip()]
                    all_chunks.append(
                        {
                            "id": row.get("id") or f"csv:{path.stem}:{row_idx}",
                            "text": f"{term}: {defn}" if term else defn,
                            "metadata": {
                                "term": term,
                                "aliases": aliases,
                                "domain": row.get("domain") or "general_medical",
                                "source": row.get("source") or path.stem,
                                "source_title": row.get("source_title") or path.stem,
                                "source_url": row.get("source_url") or "",
                            },
                        }
                    )
        elif suffix in {".md", ".txt"}:
            raw_text = path.read_text(encoding="utf-8", errors="ignore")
            all_chunks.extend(_chunk_markdown_or_text(path, raw_text))

    return all_chunks


def ingest_direct(chunks: list[dict[str, Any]], reset: bool = False) -> dict[str, Any]:
    """Write directly to the local FAISS store using `services/rag` modules."""
    rag_root = str(PROJECT_ROOT / "services" / "rag")
    if rag_root not in sys.path:
        sys.path.insert(0, rag_root)
    from app.vector_store import get_vector_store

    store = get_vector_store()
    if reset:
        store.reset()

    batch_size = 64
    added_total = 0
    for idx in range(0, len(chunks), batch_size):
        batch = chunks[idx : idx + batch_size]
        added_total += store.ingest(batch)
        print(f"  Indexed {min(idx + batch_size, len(chunks))}/{len(chunks)} chunks...")
    return {"ingested_count": added_total, **store.stats()}


def ingest_via_http(
    chunks: list[dict[str, Any]], reset: bool = False
) -> dict[str, Any]:
    """Send chunks to the running RAG microservice."""
    admin_token = os.environ.get("ADMIN_API_TOKEN", "").strip()
    internal_token = os.environ.get("INTERNAL_API_TOKEN", "").strip()
    admin_headers = {"Authorization": f"Bearer {admin_token}"} if admin_token else {}
    internal_headers = (
        {"Authorization": f"Bearer {internal_token}"}
        if internal_token
        else admin_headers
    )
    with httpx.Client(timeout=120.0) as client:
        if reset:
            client.post(
                f"{RAG_API_URL}/reset", headers=admin_headers
            ).raise_for_status()
        batch_size = 64
        added_total = 0
        for idx in range(0, len(chunks), batch_size):
            batch = chunks[idx : idx + batch_size]
            resp = client.post(
                f"{RAG_API_URL}/ingest",
                json={"chunks": batch},
                headers=admin_headers,
            )
            resp.raise_for_status()
            added_total += int(resp.json().get("ingested_count", 0))
            print(
                f"  Uploaded {min(idx + batch_size, len(chunks))}/{len(chunks)} chunks..."
            )
        stats = client.get(f"{RAG_API_URL}/stats", headers=internal_headers).json()
    return {"ingested_count": added_total, **stats}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Index local medical corpus files into MediScript RAG."
    )
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=DEFAULT_CORPUS_DIR,
        help="Folder containing JSON/CSV/MD medical corpus files.",
    )
    parser.add_argument(
        "--direct",
        action="store_true",
        help="Index directly to disk without requiring the RAG HTTP server running.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear existing vector store before ingesting.",
    )
    args = parser.parse_args()

    chunks = load_corpus_chunks(args.corpus_dir)
    if not chunks:
        print(f"No chunks found in {args.corpus_dir}")
        return

    print(f"Loaded {len(chunks)} medical chunks from {args.corpus_dir}.")
    if args.direct:
        result = ingest_direct(chunks, reset=args.reset)
    else:
        result = ingest_via_http(chunks, reset=args.reset)

    print("Ingestion complete:")
    print(result)


if __name__ == "__main__":
    main()
