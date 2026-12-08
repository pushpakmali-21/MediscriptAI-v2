"""Local OCR and Vision Language Model (Ollama qwen3.5:4b) engines."""

from __future__ import annotations

import base64
import os
from abc import ABC, abstractmethod
from typing import Any

import cv2
import httpx
import numpy as np


class OCREngine(ABC):
    @abstractmethod
    def extract_text(self, image_bytes: bytes) -> tuple[list[dict[str, Any]], float]:
        """
        Extracts text from image bytes.
        Returns a tuple: (list of line objects, overall confidence).
        Line object format: {"text": str, "bbox": [[x,y], ...], "confidence": float}
        """


class EasyOCREngine(OCREngine):
    def __init__(self) -> None:
        import easyocr

        # Use English by default, run on CPU if GPU is not available
        self.reader = easyocr.Reader(["en"], gpu=False)

    def extract_text(self, image_bytes: bytes) -> tuple[list[dict[str, Any]], float]:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image bytes for EasyOCR")

        results = self.reader.readtext(img, detail=1)
        lines: list[dict[str, Any]] = []
        confidences: list[float] = []
        for bbox, text, prob in results:
            line_bbox = [[float(pt[0]), float(pt[1])] for pt in bbox]
            word_tokens = [w for w in str(text).split() if w.strip()]
            words = [
                {"text": tok, "confidence": float(prob), "bbox": line_bbox}
                for tok in word_tokens
            ]
            lines.append(
                {
                    "text": text,
                    "bbox": line_bbox,
                    "confidence": float(prob),
                    "words": words,
                    "extraction_source": "easyocr",
                    "vlm_derived": False,
                }
            )
            confidences.append(float(prob))

        overall_conf = sum(confidences) / len(confidences) if confidences else 0.0
        return lines, overall_conf


class OllamaVLMEngine(OCREngine):
    """
    Local Vision-Language Model OCR powered by Ollama (default: qwen3.5:4b).
    Excels at cursive doctor handwriting, mixed printed/handwritten pads,
    and ignoring struck-through text.
    """

    def __init__(
        self,
        model_name: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        self.model_name = model_name or os.environ.get("OLLAMA_VLM_MODEL", "qwen3.5:4b")
        self.base_url = (
            base_url or os.environ.get("OLLAMA_URL", "http://localhost:11434")
        ).rstrip("/")
        self.timeout_seconds = timeout_seconds

    def extract_text(self, image_bytes: bytes) -> tuple[list[dict[str, Any]], float]:
        b64_img = base64.b64encode(image_bytes).decode("ascii")
        prompt = (
            "You are a precise medical document transcription assistant. "
            "Transcribe ALL readable text from this medical prescription or report image "
            "line by line in reading order. Keep exact drug names, dosages, frequencies "
            "(such as 1-0-1, OD, BD, TDS, SOS), lab values, and clinical notes. "
            "Ignore any text that is visibly crossed out or struck through. "
            "Output ONLY the transcribed lines with no extra commentary."
        )

        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model_name,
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
            content = (resp.json().get("message") or {}).get("content", "").strip()

        raw_lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        lines = [
            {
                "text": ln,
                "bbox": [],
                "confidence": 0.85,
                "words": [{"text": tok, "confidence": 0.85} for tok in ln.split()],
                "extraction_source": "ollama_vlm",
                "vlm_derived": True,
            }
            for ln in raw_lines
        ]
        return lines, (0.85 if lines else 0.0)


class HybridLocalOCREngine(OCREngine):
    """
    Runs EasyOCR first for fast bounding boxes on printed text, then
    enhances/falls back to local Ollama VLM (qwen3.5:4b) when EasyOCR
    confidence is low or handwriting is detected.
    """

    def __init__(self, confidence_threshold: float | None = None) -> None:
        self.easyocr = EasyOCREngine()
        self.vlm = OllamaVLMEngine()
        self.threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else float(os.environ.get("VLM_FALLBACK_THRESHOLD", "0.60"))
        )

    def extract_text(self, image_bytes: bytes) -> tuple[list[dict[str, Any]], float]:
        easy_lines, easy_conf = self.easyocr.extract_text(image_bytes)
        if easy_lines and easy_conf >= self.threshold:
            return easy_lines, easy_conf

        try:
            vlm_lines, vlm_conf = self.vlm.extract_text(image_bytes)
            if vlm_lines:
                return vlm_lines, vlm_conf
        except (httpx.HTTPError, ValueError, RuntimeError):
            pass

        return easy_lines, easy_conf


class VisionAPIError(Exception):
    pass


class GoogleVisionEngine(OCREngine):
    def __init__(self) -> None:
        try:
            from google.cloud import vision

            self.client = vision.ImageAnnotatorClient()
        except ImportError:
            self.client = None

    def extract_text(self, image_bytes: bytes) -> tuple[list[dict[str, Any]], float]:
        if not self.client:
            raise RuntimeError("google-cloud-vision is not installed.")
        from google.cloud import vision

        image = vision.Image(content=image_bytes)
        response = self.client.document_text_detection(image=image)

        if response.error.message:
            raise VisionAPIError(f"Google Vision API Error: {response.error.message}")

        lines: list[dict[str, Any]] = []
        confidences: list[float] = []

        for page in response.full_text_annotation.pages:
            for block in page.blocks:
                for paragraph in block.paragraphs:
                    text = " ".join(
                        "".join(symbol.text for symbol in word.symbols)
                        for word in paragraph.words
                    ).strip()
                    if text:
                        vertices = paragraph.bounding_box.vertices
                        bbox = [[v.x, v.y] for v in vertices]
                        prob = float(paragraph.confidence)
                        lines.append({"text": text, "bbox": bbox, "confidence": prob})
                        confidences.append(prob)

        overall_conf = sum(confidences) / len(confidences) if confidences else 0.0
        return lines, overall_conf


def get_ocr_engine() -> OCREngine:
    engine_type = os.environ.get("OCR_ENGINE", "hybrid").lower()
    if engine_type == "google":
        return GoogleVisionEngine()
    if engine_type in {"ollama_vlm", "vlm", "qwen"}:
        return OllamaVLMEngine()
    if engine_type == "easyocr":
        return EasyOCREngine()
    return HybridLocalOCREngine()
