"""Content-based upload validation, size/page/pixel limits, and safe temp-file staging."""

from __future__ import annotations

import contextlib
import logging
import os
import re
import tempfile
import uuid
import warnings
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from typing import Any

import pymupdf
from fastapi import Request, UploadFile, status
from fastapi.responses import JSONResponse
from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
DEFAULT_MAX_DOCUMENT_PAGES = 15
DEFAULT_MAX_IMAGE_PIXELS = 25_000_000
DEFAULT_REQUEST_TIMEOUT_SECONDS = 180

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_PNG_IEND = b"\x00\x00\x00\x00IEND\xaeB`\x82"
_JPEG_MAGIC = b"\xff\xd8\xff"
_PDF_MAGIC = b"%PDF-"

_FORBIDDEN_SIGNATURES: list[tuple[bytes, str, str]] = [
    (b"MZ", "UNSUPPORTED_EXECUTABLE", "Executable files are not allowed."),
    (b"\x7fELF", "UNSUPPORTED_EXECUTABLE", "Executable files are not allowed."),
    (
        b"\xfe\xed\xfa\xce",
        "UNSUPPORTED_EXECUTABLE",
        "Executable files are not allowed.",
    ),
    (
        b"\xfe\xed\xfa\xcf",
        "UNSUPPORTED_EXECUTABLE",
        "Executable files are not allowed.",
    ),
    (
        b"\xce\xfa\xed\xfe",
        "UNSUPPORTED_EXECUTABLE",
        "Executable files are not allowed.",
    ),
    (
        b"\xcf\xfa\xed\xfe",
        "UNSUPPORTED_EXECUTABLE",
        "Executable files are not allowed.",
    ),
    (
        b"\xca\xfe\xba\xbe",
        "UNSUPPORTED_EXECUTABLE",
        "Executable or bytecode files are not allowed.",
    ),
    (b"PK\x03\x04", "UNSUPPORTED_ARCHIVE", "Archive files are not allowed."),
    (b"PK\x05\x06", "UNSUPPORTED_ARCHIVE", "Archive files are not allowed."),
    (b"Rar!", "UNSUPPORTED_ARCHIVE", "Archive files are not allowed."),
    (
        b"\x1f\x8b\x08",
        "UNSUPPORTED_ARCHIVE",
        "Compressed archive files are not allowed.",
    ),
    (b"7z\xbc\xaf\x27\x1c", "UNSUPPORTED_ARCHIVE", "Archive files are not allowed."),
    (
        b"GIF87a",
        "UNSUPPORTED_MEDIA_TYPE",
        "GIF images are not supported; upload PDF, PNG, or JPEG.",
    ),
    (
        b"GIF89a",
        "UNSUPPORTED_MEDIA_TYPE",
        "GIF images are not supported; upload PDF, PNG, or JPEG.",
    ),
    (b"#!", "UNSUPPORTED_SCRIPT", "Script files are not allowed."),
]

_FORBIDDEN_EXTENSIONS = {
    ".exe",
    ".dll",
    ".bat",
    ".cmd",
    ".sh",
    ".ps1",
    ".js",
    ".mjs",
    ".html",
    ".htm",
    ".svg",
    ".php",
    ".py",
    ".jar",
    ".zip",
}

_PDF_DANGEROUS_XREF_RE = re.compile(
    r"/(?:JavaScript|JS|Launch|RichMedia|EmbeddedFiles|EmbeddedFile|FileAttachment|SubmitForm|ImportData)\b",
    re.IGNORECASE,
)

_PDF_OPEN_ACTION_RE = re.compile(r"/(?:OpenAction|AA)\b")

_SAFE_EXTENSIONS = {
    "pdf": ".pdf",
    "png": ".png",
    "jpeg": ".jpg",
    "text": ".txt",
}


class UploadValidationError(Exception):
    """Structured 4xx error for invalid, malformed, or dangerous uploads."""

    def __init__(self, status_code: int, error_code: str, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.error_code = error_code
        self.detail = detail


async def upload_validation_exception_handler(
    _request: Request, exc: UploadValidationError
) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, "error_code": exc.error_code},
    )


def get_max_upload_bytes() -> int:
    return int(os.environ.get("MAX_UPLOAD_BYTES", str(DEFAULT_MAX_UPLOAD_BYTES)))


def get_max_document_pages() -> int:
    return int(
        os.environ.get(
            "MAX_DOCUMENT_PAGES",
            os.environ.get("MAX_OCR_PAGES", str(DEFAULT_MAX_DOCUMENT_PAGES)),
        )
    )


def get_max_image_pixels() -> int:
    return int(os.environ.get("MAX_IMAGE_PIXELS", str(DEFAULT_MAX_IMAGE_PIXELS)))


def get_request_timeout_seconds() -> int:
    return int(
        os.environ.get("REQUEST_TIMEOUT_SECONDS", str(DEFAULT_REQUEST_TIMEOUT_SECONDS))
    )


class BodySizeLimitMiddleware:
    """Pure ASGI middleware enforcing a strict request body cap before buffering."""

    def __init__(self, app: Any, overhead_bytes: int = 262_144) -> None:
        self.app = app
        self.overhead_bytes = overhead_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        max_body = get_max_upload_bytes() + self.overhead_bytes
        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in scope.get("headers", [])
        }
        content_length_raw = headers.get("content-length")
        if content_length_raw is not None:
            try:
                content_length = int(content_length_raw)
            except ValueError:
                content_length = -1
            if content_length < 0:
                resp = JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={
                        "detail": "Invalid Content-Length header.",
                        "error_code": "INVALID_CONTENT_LENGTH",
                    },
                )
                await resp(scope, receive, send)
                return
            if content_length > max_body:
                resp = JSONResponse(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    content={
                        "detail": f"Request body exceeds maximum allowed size ({get_max_upload_bytes() // (1024 * 1024)} MB).",
                        "error_code": "PAYLOAD_TOO_LARGE",
                    },
                )
                await resp(scope, receive, send)
                return

        received = 0

        async def limited_receive() -> dict[str, Any]:
            nonlocal received
            message = await receive()
            if message.get("type") == "http.request":
                body = message.get("body", b"")
                received += len(body)
                if received > max_body:
                    raise UploadValidationError(
                        status.HTTP_413_CONTENT_TOO_LARGE,
                        "PAYLOAD_TOO_LARGE",
                        f"Request body exceeds maximum allowed size ({get_max_upload_bytes() // (1024 * 1024)} MB).",
                    )
            return message

        try:
            await self.app(scope, limited_receive, send)
        except UploadValidationError as exc:
            resp = JSONResponse(
                status_code=exc.status_code,
                content={"detail": exc.detail, "error_code": exc.error_code},
            )
            await resp(scope, receive, send)


async def read_upload_limited(
    upload: UploadFile, max_bytes: int | None = None
) -> bytes:
    """Read an UploadFile in chunks, aborting immediately if max_bytes is exceeded."""
    limit = max_bytes if max_bytes is not None else get_max_upload_bytes()
    declared_size = getattr(upload, "size", None)
    if isinstance(declared_size, int) and declared_size > limit:
        raise UploadValidationError(
            status.HTTP_413_CONTENT_TOO_LARGE,
            "PAYLOAD_TOO_LARGE",
            f"Uploaded file exceeds maximum allowed size ({limit // (1024 * 1024)} MB).",
        )

    chunks: list[bytes] = []
    total = 0
    chunk_size = 65_536
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise UploadValidationError(
                status.HTTP_413_CONTENT_TOO_LARGE,
                "PAYLOAD_TOO_LARGE",
                f"Uploaded file exceeds maximum allowed size ({limit // (1024 * 1024)} MB).",
            )
        chunks.append(chunk)

    data = b"".join(chunks)
    if not data:
        raise UploadValidationError(
            status.HTTP_400_BAD_REQUEST,
            "EMPTY_FILE",
            "Uploaded file is empty.",
        )
    return data


def _check_forbidden_prefix(data: bytes, filename: str = "") -> None:
    ext = Path(filename or "").suffix.lower()
    if ext in _FORBIDDEN_EXTENSIONS:
        raise UploadValidationError(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            "FORBIDDEN_FILE_EXTENSION",
            f"File type '{ext}' is not permitted.",
        )

    for sig, code, msg in _FORBIDDEN_SIGNATURES:
        if data.startswith(sig):
            raise UploadValidationError(
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                code,
                msg,
            )

    head_lower = data[:512].lstrip().lower()
    if head_lower.startswith((b"<!doctype", b"<html", b"<script", b"<svg", b"<?xml")):
        raise UploadValidationError(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            "UNSUPPORTED_MARKUP_OR_SCRIPT",
            "HTML, SVG, XML, and script uploads are not allowed.",
        )


def detect_content_kind(
    data: bytes,
    *,
    allow_plain_text: bool = False,
    filename: str = "",
) -> str:
    """
    Determine upload type strictly from magic bytes / content structure.
    Never trusts client Content-Type or filename extension to accept a format.
    """
    if not data:
        raise UploadValidationError(
            status.HTTP_400_BAD_REQUEST,
            "EMPTY_FILE",
            "Uploaded file is empty.",
        )

    _check_forbidden_prefix(data, filename=filename)

    if data.startswith(_PDF_MAGIC):
        return "pdf"
    if data.startswith(_PNG_MAGIC):
        return "png"
    if data.startswith(_JPEG_MAGIC):
        return "jpeg"

    # Reject polyglots where %PDF- or binary executable/archive headers appear after offset 0
    if b"%PDF-" in data[:2048]:
        raise UploadValidationError(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "POLYGLOT_PDF",
            "Malformed or polyglot PDF header detected.",
        )

    if allow_plain_text:
        if b"\x00" in data:
            raise UploadValidationError(
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                "UNSUPPORTED_BINARY_FILE",
                "Unsupported binary file content. Upload a valid PDF, PNG, JPEG, or UTF-8 text file.",
            )
        try:
            decoded = data.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise UploadValidationError(
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                "UNSUPPORTED_FILE_TYPE",
                "Unsupported file content. Upload a valid PDF, PNG, JPEG, or UTF-8 text file.",
            ) from exc

        stripped = decoded.strip()
        if not stripped:
            raise UploadValidationError(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "NO_READABLE_TEXT",
                "Uploaded text file contains no readable text.",
            )
        lowered = stripped.lower()
        if any(tag in lowered for tag in ("<script", "<html", "<!doctype")):
            raise UploadValidationError(
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                "UNSUPPORTED_MARKUP_OR_SCRIPT",
                "Markup or script content is not allowed.",
            )
        # Reject text files pretending to be PDF/images
        claimed_ext = Path(filename or "").suffix.lower()
        if claimed_ext in {".pdf", ".png", ".jpg", ".jpeg", ".webp"}:
            raise UploadValidationError(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "INVALID_FILE_SIGNATURE",
                "File content does not match a valid PDF, PNG, or JPEG signature.",
            )
        return "text"

    raise UploadValidationError(
        status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        "UNSUPPORTED_FILE_TYPE",
        "Unsupported file content. Only valid PDF, PNG, and JPEG files are accepted.",
    )


def validate_pdf_bytes(
    data: bytes,
    *,
    max_pages: int | None = None,
    max_pixels: int | None = None,
) -> int:
    """
    Validate a PDF by opening it in PyMuPDF and enforcing structural, security,
    page-count, and raster-dimension limits. Returns validated page count.
    """
    page_limit = max_pages if max_pages is not None else get_max_document_pages()
    pixel_limit = max_pixels if max_pixels is not None else get_max_image_pixels()

    if not data.startswith(_PDF_MAGIC):
        raise UploadValidationError(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "INVALID_PDF_MAGIC",
            "Invalid PDF signature.",
        )

    eof_idx = data.rfind(b"%%EOF")
    if eof_idx < 0:
        raise UploadValidationError(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "TRUNCATED_PDF",
            "Truncated or malformed PDF (missing %%EOF trailer).",
        )

    trailing = data[eof_idx + 5 :].strip()
    if trailing:
        raise UploadValidationError(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "POLYGLOT_PDF",
            "Suspicious trailing payload detected after PDF %%EOF.",
        )

    tail_window = data[max(0, eof_idx - 4096) : eof_idx]
    if b"startxref" not in tail_window:
        raise UploadValidationError(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "TRUNCATED_PDF",
            "Truncated or malformed PDF (missing startxref table).",
        )

    # Reject PDF+HTML / PDF+ZIP polyglot headers before the first PDF object/stream
    first_obj = data.find(b" obj")
    pre_obj_slice = data[: first_obj if first_obj > 0 else min(len(data), 1024)].lower()
    if any(
        marker in pre_obj_slice
        for marker in (b"<html", b"<script", b"<!doctype", b"pk\x03\x04")
    ):
        raise UploadValidationError(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "POLYGLOT_PDF",
            "Polyglot content detected in PDF header.",
        )

    pymupdf.TOOLS.mupdf_warnings(reset=True)
    doc = None
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except (ValueError, RuntimeError, OSError) as exc:
        raise UploadValidationError(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "CORRUPT_PDF",
            f"Unable to parse PDF document: {exc!s}",
        ) from exc

    try:
        if doc.is_encrypted or doc.needs_pass:
            raise UploadValidationError(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "ENCRYPTED_PDF",
                "Encrypted or password-protected PDFs are not supported.",
            )

        warnings_text = (pymupdf.TOOLS.mupdf_warnings() or "").strip()
        if warnings_text:
            lowered_warn = warnings_text.lower()
            if any(
                k in lowered_warn
                for k in (
                    "repair",
                    "broken",
                    "cannot find startxref",
                    "format error",
                    "expected",
                    "syntax error",
                    "truncated",
                )
            ):
                raise UploadValidationError(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    "TRUNCATED_PDF",
                    "PDF structure is broken or truncated.",
                )

        page_count = len(doc)
        if page_count <= 0:
            raise UploadValidationError(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "ZERO_PAGE_PDF",
                "PDF document contains zero pages.",
            )
        if page_count > page_limit:
            raise UploadValidationError(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "PAGE_LIMIT_EXCEEDED",
                f"PDF has {page_count} pages, exceeding the limit of {page_limit} pages.",
            )

        if doc.embfile_count() > 0:
            raise UploadValidationError(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "PDF_EMBEDDED_FILES",
                "PDFs containing embedded files are rejected for security.",
            )

        for xref in range(1, doc.xref_length()):
            try:
                obj_str = doc.xref_object(xref, compressed=False)
            except (RuntimeError, ValueError):
                continue
            match = _PDF_DANGEROUS_XREF_RE.search(obj_str)
            if match:
                token = match.group(0).lower()
                if "js" in token or "javascript" in token:
                    raise UploadValidationError(
                        status.HTTP_422_UNPROCESSABLE_CONTENT,
                        "PDF_JAVASCRIPT_FORBIDDEN",
                        "PDFs containing JavaScript are rejected for security.",
                    )
                if "embedded" in token or "attachment" in token:
                    raise UploadValidationError(
                        status.HTTP_422_UNPROCESSABLE_CONTENT,
                        "PDF_EMBEDDED_FILES",
                        "PDFs containing embedded files or attachments are rejected.",
                    )
                raise UploadValidationError(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    "PDF_ACTIVE_CONTENT_FORBIDDEN",
                    "PDFs containing active launch/form actions are rejected for security.",
                )
            if _PDF_OPEN_ACTION_RE.search(obj_str):
                raise UploadValidationError(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    "PDF_ACTIVE_CONTENT_FORBIDDEN",
                    "PDFs containing automatic open/additional actions are rejected for security.",
                )

        # Verify every page loads cleanly and stays within pixel budget at 2x raster scale
        pymupdf.TOOLS.mupdf_warnings(reset=True)
        for idx in range(page_count):
            page = doc.load_page(idx)
            rect = page.rect
            est_pixels = int(abs(rect.width) * 2 * abs(rect.height) * 2)
            if est_pixels > pixel_limit:
                raise UploadValidationError(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    "PDF_PAGE_DIMENSIONS_TOO_LARGE",
                    f"PDF page {idx + 1} exceeds maximum pixel dimensions.",
                )
            _ = page.get_text()

        page_warnings = (pymupdf.TOOLS.mupdf_warnings() or "").strip()
        if page_warnings and any(
            k in page_warnings.lower() for k in ("error", "corrupt", "broken", "zlib")
        ):
            raise UploadValidationError(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "CORRUPT_PDF",
                "PDF stream is corrupt or truncated.",
            )

        return page_count
    finally:
        if doc is not None:
            doc.close()


def validate_image_bytes(
    data: bytes,
    expected_kind: str,
    *,
    max_pixels: int | None = None,
) -> tuple[int, int]:
    """
    Validate PNG or JPEG bytes with strict trailer checks, decompression-bomb
    protection via Image.MAX_IMAGE_PIXELS, verify(), and full pixel decode.
    """
    pixel_limit = max_pixels if max_pixels is not None else get_max_image_pixels()

    if expected_kind == "png":
        if not data.startswith(_PNG_MAGIC):
            raise UploadValidationError(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "INVALID_IMAGE_SIGNATURE",
                "Invalid PNG signature.",
            )
        iend_pos = data.rfind(_PNG_IEND)
        if iend_pos < 0:
            raise UploadValidationError(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "TRUNCATED_IMAGE",
                "Truncated PNG image (missing IEND marker).",
            )
        trailing = data[iend_pos + len(_PNG_IEND) :].strip()
        if trailing:
            raise UploadValidationError(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "POLYGLOT_IMAGE",
                "Suspicious trailing payload detected after PNG IEND marker.",
            )
        expected_format = "PNG"
    elif expected_kind == "jpeg":
        if not data.startswith(_JPEG_MAGIC):
            raise UploadValidationError(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "INVALID_IMAGE_SIGNATURE",
                "Invalid JPEG signature.",
            )
        stripped = data.rstrip(b"\x00 \t\r\n")
        if not stripped.endswith(b"\xff\xd9"):
            raise UploadValidationError(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "TRUNCATED_IMAGE",
                "Truncated or polyglot JPEG image (missing EOI marker at end of stream).",
            )
        # Reject ZIP/HTML polyglot chunks appended near end or hidden in segments
        last_eoi = stripped.rfind(b"\xff\xd9")
        if (
            b"PK\x03\x04" in data[max(0, len(data) - 4096) :]
            or b"<script" in data.lower()
        ):
            raise UploadValidationError(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "POLYGLOT_IMAGE",
                "Suspicious polyglot payload detected inside JPEG image.",
            )
        _ = last_eoi
        expected_format = "JPEG"
    else:
        raise UploadValidationError(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            "UNSUPPORTED_FILE_TYPE",
            "Only PNG and JPEG images are supported.",
        )

    prev_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = pixel_limit
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as img:
                if img.format != expected_format:
                    raise UploadValidationError(
                        status.HTTP_422_UNPROCESSABLE_CONTENT,
                        "INVALID_IMAGE_FORMAT",
                        f"Decoded image format '{img.format}' does not match signature '{expected_format}'.",
                    )
                w, h = img.size
                if w <= 0 or h <= 0:
                    raise UploadValidationError(
                        status.HTTP_422_UNPROCESSABLE_CONTENT,
                        "CORRUPT_IMAGE",
                        "Image has zero dimensions.",
                    )
                if w * h > pixel_limit:
                    raise UploadValidationError(
                        status.HTTP_422_UNPROCESSABLE_CONTENT,
                        "IMAGE_PIXEL_LIMIT_EXCEEDED",
                        f"Image resolution ({w}x{h} = {w * h} px) exceeds limit of {pixel_limit} pixels.",
                    )
                img.verify()

            # Second pass forces full decompression to catch truncated image data
            with Image.open(BytesIO(data)) as img_load:
                img_load.load()
                return img_load.size
    except UploadValidationError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise UploadValidationError(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "IMAGE_PIXEL_LIMIT_EXCEEDED",
            f"Image exceeds maximum pixel safety limit ({pixel_limit} px).",
        ) from exc
    except (OSError, ValueError, SyntaxError, EOFError) as exc:
        raise UploadValidationError(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "TRUNCATED_OR_CORRUPT_IMAGE",
            f"Image file is truncated or corrupt: {exc!s}",
        ) from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max


def validate_upload_bytes(
    data: bytes,
    *,
    allow_plain_text: bool = False,
    filename: str = "",
) -> str:
    """
    Validate uploaded bytes by magic signature and full parser verification.
    Returns validated kind: 'pdf', 'png', 'jpeg', or 'text'.
    """
    kind = detect_content_kind(
        data, allow_plain_text=allow_plain_text, filename=filename
    )
    if kind == "pdf":
        validate_pdf_bytes(data)
    elif kind in {"png", "jpeg"}:
        validate_image_bytes(data, kind)
    return kind


@contextlib.contextmanager
def staged_temp_file(data: bytes, validated_kind: str) -> Iterator[Path]:
    """
    Write validated upload bytes to an isolated temp directory with a random filename
    (never using client filenames), and guarantee deletion on exit.
    """
    ext = _SAFE_EXTENSIONS.get(validated_kind, ".bin")
    with tempfile.TemporaryDirectory(prefix="mediscript_upload_") as tmpdir:
        safe_path = Path(tmpdir) / f"{uuid.uuid4().hex}{ext}"
        fd = os.open(str(safe_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
        except BaseException:
            if safe_path.exists():
                safe_path.unlink(missing_ok=True)
            raise
        try:
            yield safe_path
        finally:
            safe_path.unlink(missing_ok=True)
