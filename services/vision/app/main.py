"""Vision OCR FastAPI service supporting multi-page PDFs and local VLM fallback."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

import cv2
import fitz  # PyMuPDF
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, status
from pydantic import BaseModel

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


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"service": "vision", "status": "healthy"}


class OCRResponse(BaseModel):
    lines: list[dict[str, Any]]
    overall_confidence: float
    page_count: int = 1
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


@app.post("/ocr", response_model=OCRResponse)
async def perform_ocr(file: UploadFile) -> OCRResponse:
    if file.content_type not in ["image/jpeg", "image/png", "application/pdf"]:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid file type. Only JPEG, PNG, and PDF are supported.",
        )

    file_bytes = await file.read()
    max_pages = int(os.environ.get("MAX_OCR_PAGES", "15"))

    page_images: list[bytes] = []
    if file.content_type == "application/pdf":
        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
            if len(doc) == 0:
                raise ValueError("Empty PDF")
            for page_idx in range(min(len(doc), max_pages)):
                page = doc.load_page(page_idx)
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                page_images.append(pix.tobytes("png"))
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Failed to process PDF: {exc!s}",
            ) from exc
    else:
        page_images.append(file_bytes)

    engine = ensure_ocr_engine()
    all_lines: list[dict[str, Any]] = []
    page_confidences: list[float] = []

    for page_num, raw_page_bytes in enumerate(page_images, start=1):
        try:
            processed_bytes = preprocess_image(raw_page_bytes)
        except (ValueError, cv2.error) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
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
    return OCRResponse(
        lines=all_lines,
        overall_confidence=overall_conf,
        page_count=len(page_images),
        status="success",
    )
