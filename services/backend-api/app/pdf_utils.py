"""
Local document text extraction for digital PDFs, scanned PDFs, images, and text.
Combines strict content validation, safe randomized temp staging, PyMuPDF,
cached EasyOCR, and local Ollama VLM (qwen3.5:4b) fallback.
"""

from __future__ import annotations

import base64
import logging
import os
from dataclasses import dataclass, field
from typing import Any

import httpx
import pymupdf
from fastapi import status

from services.common.upload_validator import (
    UploadValidationError,
    get_max_document_pages,
    get_max_image_pixels,
    staged_temp_file,
    validate_upload_bytes,
)

logger = logging.getLogger(__name__)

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
    page_texts: list[str] = field(default_factory=list)
    ocr_words: list[dict[str, Any]] = field(default_factory=list)
    vlm_used: bool = False
    hidden_text_filtered: bool = False


def _get_easyocr_reader() -> Any:
    global _EASYOCR_READER
    if _EASYOCR_READER is None and easyocr is not None:
        try:
            _EASYOCR_READER = easyocr.Reader(["en"], gpu=False)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning("EasyOCR initialization skipped: %s", exc)
            return None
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


def _extract_visible_pdf_page_text(page: Any) -> tuple[str, bool]:
    """
    Extract visible PDF text spans while stripping invisible micro-font (< 2.5pt)
    or pure-white (#ffffff) text commonly used for hidden prompt injections.
    Returns `(visible_text, filtered_any_hidden_span)`.
    """
    filtered = False
    try:
        page_dict = page.get_text("dict")
    except (AttributeError, RuntimeError, ValueError):
        return page.get_text().strip(), False

    lines_out: list[str] = []
    for block in page_dict.get("blocks") or []:
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines") or []:
            spans_text: list[str] = []
            for span in line.get("spans") or []:
                text = str(span.get("text") or "")
                if not text.strip():
                    continue
                size = float(span.get("size") or 10.0)
                color = int(span.get("color") or 0)
                # Strip invisible tiny text (<2.5pt) or white text (0xFFFFFF)
                if size < 2.5 or color == 0xFFFFFF:
                    filtered = True
                    continue
                spans_text.append(text)
            joined = "".join(spans_text).strip()
            if joined:
                lines_out.append(joined)
    if filtered:
        logger.warning(
            "Filtered hidden micro-font or white-text PDF spans before extraction."
        )
    return "\n".join(lines_out).strip(), filtered


def _ocr_image_bytes(
    image_bytes: bytes,
    prefer_vlm: bool = False,
    prompt_hint: str = "medical report or prescription",
    page_num: int = 1,
) -> tuple[str, str, float, list[dict[str, Any]], bool]:
    """
    Run EasyOCR first to capture per-word confidences; invoke optional VLM fallback
    ONLY when EasyOCR is empty or below VLM_FALLBACK_THRESHOLD, and mark VLM outputs.
    """
    use_vlm_env = os.environ.get("USE_LOCAL_VLM_OCR", "true").lower() == "true"
    vlm_threshold = float(os.environ.get("VLM_FALLBACK_THRESHOLD", "0.75"))

    easy_text = ""
    easy_conf = 0.0
    words_out: list[dict[str, Any]] = []
    reader = _get_easyocr_reader()
    if reader is not None:
        try:
            results = reader.readtext(image_bytes, detail=1)
            if results:
                lines_txt: list[str] = []
                confs: list[float] = []
                for bbox, txt, prob in results:
                    txt_str = str(txt or "").strip()
                    if not txt_str:
                        continue
                    lines_txt.append(txt_str)
                    prob_f = float(prob)
                    confs.append(prob_f)
                    for word in txt_str.split():
                        words_out.append(
                            {
                                "text": word,
                                "confidence": prob_f,
                                "page": page_num,
                                "extraction_source": "easyocr",
                                "vlm_derived": False,
                            }
                        )
                easy_text = "\n".join(lines_txt).strip()
                easy_conf = sum(confs) / len(confs) if confs else 0.0
        except (ValueError, RuntimeError) as exc:
            logger.warning("EasyOCR failed: %s", exc)

    if prefer_vlm and use_vlm_env and (not easy_text or easy_conf < vlm_threshold):
        try:
            vlm_text = _transcribe_image_with_vlm_sync(image_bytes, prompt_hint)
            if vlm_text:
                vlm_words = [
                    {
                        "text": word,
                        "confidence": 0.85,
                        "page": page_num,
                        "extraction_source": "ollama_vlm",
                        "vlm_derived": True,
                    }
                    for word in vlm_text.split()
                ]
                return vlm_text, "ollama_vlm", 0.85, vlm_words, True
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            logger.warning("Local VLM fallback failed: %s", exc)

    return easy_text, ("easyocr" if easy_text else "none"), easy_conf, words_out, False


def extract_document_details(
    file_bytes: bytes,
    filename: str = "",
    content_type: str = "",
    prefer_vlm: bool = False,
    allow_plain_text: bool = True,
) -> ExtractedDocument:
    """
    Validate file by content (magic bytes + PyMuPDF/Pillow open), stage in a
    randomized temporary directory deleted on exit, and extract text.
    """
    _ = content_type  # Explicitly ignore untrusted client Content-Type header
    kind = validate_upload_bytes(
        file_bytes,
        allow_plain_text=allow_plain_text,
        filename=filename,
    )

    with staged_temp_file(file_bytes, kind) as temp_path:
        if kind == "pdf":
            max_pages = get_max_document_pages()
            max_pixels = get_max_image_pixels()
            doc = pymupdf.open(str(temp_path), filetype="pdf")
            try:
                page_count = len(doc)
                if page_count <= 0:
                    raise UploadValidationError(
                        status.HTTP_422_UNPROCESSABLE_CONTENT,
                        "ZERO_PAGE_PDF",
                        "PDF document contains zero pages.",
                    )
                if page_count > max_pages:
                    raise UploadValidationError(
                        status.HTTP_422_UNPROCESSABLE_CONTENT,
                        "PAGE_LIMIT_EXCEEDED",
                        f"PDF has {page_count} pages, exceeding the limit of {max_pages}.",
                    )

                pages_text: list[str] = []
                raw_page_texts: list[str] = []
                hidden_filtered = False
                for idx, page in enumerate(doc, start=1):
                    txt, page_filtered = _extract_visible_pdf_page_text(page)
                    hidden_filtered = hidden_filtered or page_filtered
                    raw_page_texts.append(txt)
                    if txt:
                        pages_text.append(f"--- Page {idx} ---\n{txt}")

                combined_digital = "\n\n".join(pages_text).strip()
                if len(combined_digital) >= 40:
                    return ExtractedDocument(
                        text=combined_digital,
                        page_count=page_count,
                        extraction_method="pymupdf_text",
                        confidence=0.98,
                        page_texts=raw_page_texts,
                        hidden_text_filtered=hidden_filtered,
                    )

                # Scanned / image-only PDF: verify pages contain visual content before OCR
                has_visual_content = any(
                    doc.load_page(i).get_images(full=True)
                    or doc.load_page(i).get_drawings()
                    for i in range(page_count)
                )
                if not combined_digital and not has_visual_content:
                    raise UploadValidationError(
                        status.HTTP_422_UNPROCESSABLE_CONTENT,
                        "NO_READABLE_TEXT",
                        "Uploaded PDF contains no extractable text or visual content.",
                    )

                # Rasterize all pages (<= max_pages) and OCR
                ocr_pages: list[str] = []
                ocr_page_texts: list[str] = []
                all_words: list[dict[str, Any]] = []
                methods: list[str] = []
                confs: list[float] = []
                any_vlm = False
                for idx in range(page_count):
                    pix = doc.load_page(idx).get_pixmap(matrix=pymupdf.Matrix(2, 2))
                    if pix.width * pix.height > max_pixels:
                        raise UploadValidationError(
                            status.HTTP_422_UNPROCESSABLE_CONTENT,
                            "IMAGE_PIXEL_LIMIT_EXCEEDED",
                            "Rendered PDF page exceeds maximum pixel limit.",
                        )
                    png_bytes = pix.tobytes("png")
                    txt, method, conf, p_words, used_vlm = _ocr_image_bytes(
                        png_bytes,
                        prefer_vlm=prefer_vlm,
                        prompt_hint="scanned medical report page",
                        page_num=idx + 1,
                    )
                    ocr_page_texts.append(txt)
                    all_words.extend(p_words)
                    any_vlm = any_vlm or used_vlm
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
                        page_texts=ocr_page_texts,
                        ocr_words=all_words,
                        vlm_used=any_vlm,
                        hidden_text_filtered=hidden_filtered,
                    )

                if combined_digital:
                    return ExtractedDocument(
                        text=combined_digital,
                        page_count=page_count,
                        extraction_method="pymupdf_text",
                        confidence=0.95,
                        page_texts=raw_page_texts,
                        hidden_text_filtered=hidden_filtered,
                    )

                raise UploadValidationError(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    "NO_READABLE_TEXT",
                    "Uploaded PDF contains no extractable text.",
                )
            finally:
                doc.close()

        if kind == "text":
            decoded = temp_path.read_text(encoding="utf-8").strip()
            if not decoded:
                raise UploadValidationError(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    "NO_READABLE_TEXT",
                    "Uploaded text file contains no readable text.",
                )
            return ExtractedDocument(
                text=decoded,
                page_count=1,
                extraction_method="plain_text",
                confidence=1.0,
                page_texts=[decoded],
            )

        # Validated PNG or JPEG image
        validated_bytes = temp_path.read_bytes()
        ocr_text, method, conf, words_out, vlm_used = _ocr_image_bytes(
            validated_bytes,
            prefer_vlm=prefer_vlm,
            prompt_hint="handwritten prescription or medical report image",
            page_num=1,
        )
        if not ocr_text:
            raise UploadValidationError(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "NO_READABLE_TEXT",
                "No readable text could be extracted from the uploaded image.",
            )
        return ExtractedDocument(
            text=ocr_text,
            page_count=1,
            extraction_method=method,
            confidence=conf,
            page_texts=[ocr_text],
            ocr_words=words_out,
            vlm_used=vlm_used,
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
