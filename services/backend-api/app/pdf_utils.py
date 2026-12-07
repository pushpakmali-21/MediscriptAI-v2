"""
Local document text extraction for digital PDFs, scanned PDFs, images, and text.
Combines PyMuPDF, cached EasyOCR, and local Ollama VLM (qwen3.5:4b) fallback.
"""

from __future__ import annotations

import base64
import logging
import os
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

try:
    import easyocr
except ImportError:
    easyocr = None

_EASYOCR_READER: Any = None


@dataclass
class ExtractedDocument:
    """Result of local document text extraction."""

    text: str
    page_count: int
    extraction_method: str
    confidence: float


def _get_easyocr_reader() -> Any:
    global _EASYOCR_READER
    if _EASYOCR_READER is None and easyocr is not None:
        _EASYOCR_READER = easyocr.Reader(["en"], gpu=False)
    return _EASYOCR_READER


def _transcribe_image_with_vlm_sync(
    image_bytes: bytes,
    prompt_hint: str = "medical report or prescription",
) -> str:
    """Transcribe an image locally using Ollama's vision-capable model (qwen3.5:4b)."""
    ollama_url = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    vlm_model = os.environ.get("OLLAMA_VLM_MODEL", "qwen3.5:4b")
    b64_img = base64.b64encode(image_bytes).decode("ascii")
    prompt = (
        f"You are a precise medical OCR transcriber reading a {prompt_hint}. "
        "Transcribe ALL readable text in order, keeping exact medicine names, dosages, "
        "frequencies (e.g. 1-0-1, OD, BD, TDS, SOS), lab values, units, and pathology findings. "
        "Skip any text that is visibly crossed out / struck through. "
        "Return ONLY the transcribed text."
    )
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(
            f"{ollama_url}/api/chat",
            json={
                "model": vlm_model,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [b64_img],
                    }
                ],
                "stream": False,
                "think": False,
            },
        )
        resp.raise_for_status()
        return (resp.json().get("message") or {}).get("content", "").strip()


async def transcribe_image_with_vlm(
    image_bytes: bytes,
    prompt_hint: str = "handwritten prescription or scanned medical report",
) -> str:
    """Async transcription of image bytes using local Ollama vision model (qwen3.5:4b)."""
    ollama_url = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    vlm_model = os.environ.get("OLLAMA_VLM_MODEL", "qwen3.5:4b")
    b64_img = base64.b64encode(image_bytes).decode("ascii")
    prompt = (
        f"You are a precise medical OCR transcriber reading a {prompt_hint}. "
        "Transcribe ALL readable text in order, keeping exact medicine names, dosages, "
        "frequencies (e.g. 1-0-1, OD, BD, TDS, SOS), lab values, units, and pathology findings. "
        "Skip any text that is visibly crossed out / struck through. "
        "Return ONLY the transcribed text."
    )
    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=5.0)) as client:
        resp = await client.post(
            f"{ollama_url}/api/chat",
            json={
                "model": vlm_model,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [b64_img],
                    }
                ],
                "stream": False,
                "think": False,
            },
        )
        resp.raise_for_status()
        return (resp.json().get("message") or {}).get("content", "").strip()


def _ocr_image_bytes(
    image_bytes: bytes,
    prefer_vlm: bool = False,
    prompt_hint: str = "medical report or prescription",
) -> tuple[str, str, float]:
    """Run EasyOCR and optionally enhance with local Ollama VLM (qwen3.5:4b)."""
    use_vlm_env = os.environ.get("USE_LOCAL_VLM_OCR", "true").lower() == "true"
    vlm_threshold = float(os.environ.get("VLM_FALLBACK_THRESHOLD", "0.60"))

    if prefer_vlm and use_vlm_env:
        try:
            vlm_text = _transcribe_image_with_vlm_sync(image_bytes, prompt_hint)
            if vlm_text:
                return vlm_text, "ollama_vlm", 0.85
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            logger.warning("Local VLM OCR failed, falling back to EasyOCR: %s", exc)

    easy_text = ""
    easy_conf = 0.0
    reader = _get_easyocr_reader()
    if reader is not None:
        try:
            results = reader.readtext(image_bytes, detail=1)
            if results:
                easy_text = "\n".join(str(r[1]) for r in results if r[1]).strip()
                confs = [float(r[2]) for r in results]
                easy_conf = sum(confs) / len(confs) if confs else 0.0
        except (ValueError, RuntimeError) as exc:
            logger.warning("EasyOCR failed: %s", exc)

    if use_vlm_env and (not easy_text or easy_conf < vlm_threshold):
        try:
            vlm_text = _transcribe_image_with_vlm_sync(image_bytes, prompt_hint)
            if vlm_text:
                return vlm_text, "ollama_vlm", 0.85
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            logger.warning("Local VLM fallback failed: %s", exc)

    return easy_text, ("easyocr" if easy_text else "none"), easy_conf


def extract_document_details(
    file_bytes: bytes,
    filename: str = "",
    content_type: str = "",
    prefer_vlm: bool = False,
) -> ExtractedDocument:
    """
    Extract text and metadata from digital PDFs, scanned multi-page PDFs,
    images (via EasyOCR + qwen3.5:4b VLM), or plain text files.
    """
    lower_name = filename.lower()
    lower_type = content_type.lower()

    # 1. PDF handling (digital multi-page text first, then rasterized OCR per page)
    if (lower_name.endswith(".pdf") or "pdf" in lower_type) and fitz is not None:
        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
            page_count = len(doc)
            pages_text: list[str] = []
            for idx, page in enumerate(doc, start=1):
                txt = page.get_text().strip()
                if txt:
                    pages_text.append(f"--- Page {idx} ---\n{txt}")

            combined_digital = "\n\n".join(pages_text).strip()
            # Digital PDF check: at least ~40 chars of selectable text overall
            if len(combined_digital) >= 40:
                return ExtractedDocument(
                    text=combined_digital,
                    page_count=page_count,
                    extraction_method="pymupdf_text",
                    confidence=0.98,
                )

            # Scanned / image-only PDF: rasterize each page and OCR
            max_pages = int(os.environ.get("MAX_OCR_PAGES", "10"))
            ocr_pages: list[str] = []
            methods: list[str] = []
            confs: list[float] = []
            for idx in range(min(page_count, max_pages)):
                pix = doc.load_page(idx).get_pixmap(matrix=fitz.Matrix(2, 2))
                png_bytes = pix.tobytes("png")
                txt, method, conf = _ocr_image_bytes(
                    png_bytes,
                    prefer_vlm=prefer_vlm,
                    prompt_hint="scanned medical report page",
                )
                if txt:
                    ocr_pages.append(f"--- Page {idx + 1} ---\n{txt}")
                    methods.append(method)
                    confs.append(conf)
            if ocr_pages:
                avg_conf = sum(confs) / len(confs) if confs else 0.0
                return ExtractedDocument(
                    text="\n\n".join(ocr_pages),
                    page_count=page_count,
                    extraction_method=methods[0] if methods else "ocr",
                    confidence=avg_conf,
                )
        except (ValueError, RuntimeError) as exc:
            logger.warning("PyMuPDF failed on PDF '%s': %s", filename, exc)

    # 2. Plain text / Markdown / CSV
    if lower_name.endswith((".txt", ".md", ".json", ".csv")) or lower_type.startswith(
        "text/"
    ):
        try:
            decoded = file_bytes.decode("utf-8").strip()
            if decoded:
                return ExtractedDocument(
                    text=decoded,
                    page_count=1,
                    extraction_method="plain_text",
                    confidence=1.0,
                )
        except UnicodeDecodeError:
            pass

    # 3. Image documents (JPG/PNG/WEBP)
    if lower_name.endswith(
        (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    ) or lower_type.startswith("image/"):
        ocr_text, method, conf = _ocr_image_bytes(
            file_bytes,
            prefer_vlm=prefer_vlm,
            prompt_hint="handwritten prescription or medical report image",
        )
        if ocr_text:
            return ExtractedDocument(
                text=ocr_text,
                page_count=1,
                extraction_method=method,
                confidence=conf,
            )

    # 4. Final fallback: UTF-8 text attempt
    decoded = file_bytes.decode("utf-8", errors="ignore").strip()
    if len(decoded) > 20 and "\x00" not in decoded:
        return ExtractedDocument(
            text=decoded,
            page_count=1,
            extraction_method="plain_text_fallback",
            confidence=0.9,
        )

    return ExtractedDocument(
        text="", page_count=0, extraction_method="none", confidence=0.0
    )


def extract_text_from_document(
    file_bytes: bytes,
    filename: str = "",
    content_type: str = "",
    prefer_vlm: bool = False,
) -> str:
    """Convenience wrapper returning only extracted text."""
    return extract_document_details(
        file_bytes=file_bytes,
        filename=filename,
        content_type=content_type,
        prefer_vlm=prefer_vlm,
    ).text
