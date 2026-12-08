"""Vision OCR FastAPI service supporting multi-page PDFs and local VLM fallback."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import cv2
import numpy as np
import pymupdf
from fastapi import Depends, FastAPI, HTTPException, UploadFile, status
from pydantic import BaseModel

from services.common.auth import require_internal_auth
from services.common.upload_validator import (
    BodySizeLimitMiddleware,
    UploadValidationError,
    get_max_document_pages,
    read_upload_limited,
    staged_temp_file,
    upload_validation_exception_handler,
    validate_upload_bytes,
)

from .engine import OCREngine, VisionAPIError, get_ocr_engine

ocr_engine: OCREngine | None = None


def ensure_ocr_engine() -> OCREngine:
    global ocr_engine
    if ocr_engine is None:
        ocr_engine = get_ocr_engine()
    return ocr_engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_ocr_engine()
    yield


app = FastAPI(title="Vision OCR Service", lifespan=lifespan)
app.add_middleware(BodySizeLimitMiddleware)
app.add_exception_handler(UploadValidationError, upload_validation_exception_handler)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"service": "vision", "status": "healthy"}


class OCRResponse(BaseModel):
    lines: list[dict[str, Any]]
    overall_confidence: float
    page_count: int = 1
    vlm_used: bool = False
    extraction_source: str = "easyocr"
    status: str


def preprocess_image(image_bytes: bytes) -> bytes:
    """Scale down oversized images and apply grayscale denoising for OCR."""
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")

    h, w = img.shape[:2]
    max_dim = 2000
    if h > max_dim or w > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    _, encoded_img = cv2.imencode(".jpg", denoised)
    return encoded_img.tobytes()


@app.post(
    "/ocr",
    response_model=OCRResponse,
    dependencies=[Depends(require_internal_auth)],
)
async def perform_ocr(file: UploadFile) -> OCRResponse:
    file_bytes = await read_upload_limited(file)
    kind = validate_upload_bytes(
        file_bytes,
        allow_plain_text=False,
        filename=file.filename or "",
    )
    max_pages = get_max_document_pages()

    page_images: list[bytes] = []
    with staged_temp_file(file_bytes, kind) as temp_path:
        if kind == "pdf":
            doc = None
            try:
                doc = pymupdf.open(str(temp_path), filetype="pdf")
                if len(doc) == 0:
                    raise UploadValidationError(
                        status.HTTP_422_UNPROCESSABLE_CONTENT,
                        "ZERO_PAGE_PDF",
                        "PDF document contains zero pages.",
                    )
                if len(doc) > max_pages:
                    raise UploadValidationError(
                        status.HTTP_422_UNPROCESSABLE_CONTENT,
                        "PAGE_LIMIT_EXCEEDED",
                        f"PDF exceeds page limit of {max_pages}.",
                    )
                for page_idx in range(len(doc)):
                    page = doc.load_page(page_idx)
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2))
                    page_images.append(pix.tobytes("png"))
            except UploadValidationError:
                raise
            except (ValueError, RuntimeError, OSError) as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=f"Failed to process PDF: {exc!s}",
                ) from exc
            finally:
                if doc is not None:
                    doc.close()
        else:
            page_images.append(temp_path.read_bytes())

    engine = ensure_ocr_engine()
    all_lines: list[dict[str, Any]] = []
    page_confidences: list[float] = []

    for page_num, raw_page_bytes in enumerate(page_images, start=1):
        try:
            processed_bytes = preprocess_image(raw_page_bytes)
        except (ValueError, cv2.error) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Failed to preprocess image: {exc!s}",
            ) from exc

        try:
            lines, conf = engine.extract_text(processed_bytes)
            for ln in lines:
                ln["page"] = page_num
            all_lines.extend(lines)
            if lines:
                page_confidences.append(conf)
        except (ValueError, RuntimeError, VisionAPIError) as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"OCR Engine failed: {exc!s}",
            ) from exc

    overall_conf = (
        sum(page_confidences) / len(page_confidences) if page_confidences else 0.0
    )
    vlm_used = any(bool(ln.get("vlm_derived")) for ln in all_lines)
    extraction_source = "ollama_vlm" if vlm_used else "easyocr"
    return OCRResponse(
        lines=all_lines,
        overall_confidence=overall_conf,
        page_count=len(page_images),
        vlm_used=vlm_used,
        extraction_source=extraction_source,
        status="success",
    )
