"""Citation grounding and integrity enforcement for medical RAG responses."""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import httpx

from schemas.rag import RetrievedContextChunk
from schemas.report import GlossaryTermExplanation

logger = logging.getLogger(__name__)

# Matches explicit chunk IDs in text such as [nci:45164], [medlineplus:biopsy],
# [openfda:acetaminophen:dosage_and_administration], [core:path:gleason], [brand:crocin]
_BRACKET_CHUNK_RE = re.compile(
    r"\[(?:chunk_id\s*=\s*|Source\s+)?([A-Za-z0-9_.:#-]+(?:#part\d+)?)\]"
)
_PREFIXED_ID_RE = re.compile(
    r"\b((?:nci|medlineplus|openfda|core|brand|rx|drug|lab|path):[A-Za-z0-9_.:#-]+)\b",
    re.IGNORECASE,
)
_LEGACY_SOURCE_NUM_RE = re.compile(r"\[Source\s+(\d+)\]", re.IGNORECASE)


@dataclass
class CitationCheckResult:
    is_valid: bool
    cited_ids: list[str]
    unretrieved_ids: list[str]
    text: str


def extract_cited_ids(text: str, retrieved_count: int = 0) -> list[str]:
    """
    Extract candidate citation IDs referenced inside generated text.
    Includes `[chunk_id]`, `prefix:id` tokens, and out-of-range `[Source N]` indices.
    """
    found: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        cleaned = val.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            found.append(cleaned)

    for match in _BRACKET_CHUNK_RE.finditer(text or ""):
        raw = match.group(1).strip()
        # Ignore common English words in prose brackets unless formatted like chunk IDs
        if ":" in raw or "#" in raw or raw.startswith(("chunk_", "src_")):
            _add(raw)

    for match in _PREFIXED_ID_RE.finditer(text or ""):
        _add(match.group(1))

    for match in _LEGACY_SOURCE_NUM_RE.finditer(text or ""):
        idx = int(match.group(1))
        if idx < 1 or idx > retrieved_count:
            _add(f"Source:{idx}")

    return found


def verify_citation_integrity(
    response_text: str,
    retrieved_chunks: list[RetrievedContextChunk],
    glossary_terms: list[GlossaryTermExplanation] | None = None,
    returned_sources: list[RetrievedContextChunk] | None = None,
) -> CitationCheckResult:
    """
    Verify every citation ID mentioned in response text, glossary items,
    or returned citation objects exists in the retrieved chunk set.
    """
    allowed_ids = {str(c.chunk_id) for c in retrieved_chunks if c.chunk_id}
    cited = extract_cited_ids(response_text, retrieved_count=len(retrieved_chunks))

    for g in glossary_terms or []:
        if g.chunk_id and g.chunk_id not in cited:
            cited.append(g.chunk_id)

    for s in returned_sources or []:
        if s.chunk_id and s.chunk_id not in cited:
            cited.append(s.chunk_id)

    unretrieved = [cid for cid in cited if cid not in allowed_ids]
    return CitationCheckResult(
        is_valid=len(unretrieved) == 0,
        cited_ids=cited,
        unretrieved_ids=unretrieved,
        text=response_text,
    )


def build_grounded_downgrade_text(
    retrieved_chunks: list[RetrievedContextChunk],
) -> str:
    """Return a conservative fallback when regenerated output still cites unretrieved IDs."""
    if not retrieved_chunks:
        return (
            "I could not verify grounded reference citations for a full generated summary "
            "from the local medical knowledge base. Please consult a qualified clinician "
            "or pharmacist regarding these findings."
        )
    bullet_lines = [
        f"- **{chunk.source_title}** (`{chunk.chunk_id}`): {chunk.content[:280].strip()}"
        for chunk in retrieved_chunks[:5]
    ]
    return (
        "Unverified citations were removed. Below are verified excerpts directly from "
        "retrieved local knowledge-base sources:\n\n" + "\n".join(bullet_lines)
    )


def enforce_citation_integrity(
    initial_text: str,
    retrieved_chunks: list[RetrievedContextChunk],
    regenerate_fn: Callable[[list[str]], str] | None = None,
    glossary_terms: list[GlossaryTermExplanation] | None = None,
) -> tuple[str, bool, list[str]]:
    """
    Check citation integrity; if unretrieved IDs appear:
      1) invoke `regenerate_fn(allowed_ids)` once (if provided) for stricter grounding,
      2) if regenerated output still cites unretrieved IDs, downgrade to a safe
         retrieved-only excerpt summary.

    Returns `(final_text, was_downgraded, removed_unretrieved_ids)`.
    """
    check = verify_citation_integrity(
        initial_text, retrieved_chunks, glossary_terms=glossary_terms
    )
    if check.is_valid:
        return initial_text, False, []

    logger.warning(
        "Citation integrity check detected unretrieved IDs: %s",
        check.unretrieved_ids,
    )
    allowed_ids = [c.chunk_id for c in retrieved_chunks if c.chunk_id]

    if regenerate_fn is not None:
        try:
            regenerated = regenerate_fn(allowed_ids)
            recheck = verify_citation_integrity(
                regenerated, retrieved_chunks, glossary_terms=glossary_terms
            )
            if recheck.is_valid and regenerated.strip():
                return regenerated, False, []
            logger.warning(
                "Regenerated output still failed citation check (%s); downgrading.",
                recheck.unretrieved_ids,
            )
        except (httpx.HTTPError, OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.warning(
                "Regeneration after citation failure errored (%s); downgrading.",
                exc,
            )

    downgraded = build_grounded_downgrade_text(retrieved_chunks)
    return downgraded, True, check.unretrieved_ids


async def enforce_citation_integrity_async(
    initial_text: str,
    retrieved_chunks: list[RetrievedContextChunk],
    regenerate_fn: Callable[[list[str]], Awaitable[str]] | None = None,
    glossary_terms: list[GlossaryTermExplanation] | None = None,
) -> tuple[str, bool, list[str]]:
    """Async counterpart to `enforce_citation_integrity` for FastAPI handlers."""
    check = verify_citation_integrity(
        initial_text, retrieved_chunks, glossary_terms=glossary_terms
    )
    if check.is_valid:
        return initial_text, False, []

    logger.warning(
        "Citation integrity check detected unretrieved IDs: %s",
        check.unretrieved_ids,
    )
    allowed_ids = [c.chunk_id for c in retrieved_chunks if c.chunk_id]

    if regenerate_fn is not None:
        try:
            regenerated = await regenerate_fn(allowed_ids)
            recheck = verify_citation_integrity(
                regenerated, retrieved_chunks, glossary_terms=glossary_terms
            )
            if recheck.is_valid and regenerated.strip():
                return regenerated, False, []
            logger.warning(
                "Regenerated output still failed citation check (%s); downgrading.",
                recheck.unretrieved_ids,
            )
        except (httpx.HTTPError, OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.warning(
                "Async regeneration after citation failure errored (%s); downgrading.",
                exc,
            )

    downgraded = build_grounded_downgrade_text(retrieved_chunks)
    return downgraded, True, check.unretrieved_ids


def sanitize_returned_citations(
    returned_sources: list[RetrievedContextChunk],
    retrieved_chunks: list[RetrievedContextChunk],
) -> list[RetrievedContextChunk]:
    """Filter returned citation objects so every chunk_id belongs to `retrieved_chunks`."""
    allowed_ids = {c.chunk_id for c in retrieved_chunks if c.chunk_id}
    return [src for src in returned_sources if src.chunk_id in allowed_ids]
