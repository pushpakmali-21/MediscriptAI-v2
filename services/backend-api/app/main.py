"""
MediScript-AI Central Backend & Orchestration API.
Coordinates authenticated requests, local Vision/VLM, Entity Extraction,
Medical RAG, D2 encrypted storage, and 3-tier Safety Guardrails.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import inspect
import json
import logging
import os
import re
import secrets
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any

import httpx
from dotenv import load_dotenv
from fastapi import (
    Depends,
    FastAPI,
    Form,
    Header,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from schemas.rag import SafetyTier
from schemas.report import (
    PROMPT_VERSION,
    CitedContextStatement,
    DocumentCategory,
    ReportChatRequest,
    ReportChatResponse,
    ReportExplainResponse,
    ReportStatement,
)
from services.common.auth import (
    internal_auth_headers,
    is_production_env,
    read_secret,
)
from services.common.upload_validator import (
    BodySizeLimitMiddleware,
    UploadValidationError,
    get_request_timeout_seconds,
    read_upload_limited,
    upload_validation_exception_handler,
    validate_upload_bytes,
)

from .auth import (
    REFRESH_COOKIE_NAME,
    AdminResetPasswordRequest,
    AuthenticatedUser,
    LoginRequest,
    RegisterRequest,
    clear_auth_cookies,
    create_access_token,
    get_current_user,
    get_refresh_token_days,
    hash_password,
    hash_refresh_token,
    issue_session_cookies,
    set_auth_cookies,
    validate_auth_config,
    verify_password,
)
from .cache import DocumentCache, get_cache
from .citation_guard import (
    enforce_citation_integrity_async,
    sanitize_returned_citations,
)
from .crypto import validate_encryption_config
from .database import Database, get_db
from .ollama_client import (
    MEDICAL_DISCLAIMER,
    OLLAMA_MODEL,
    OLLAMA_VLM_MODEL,
    answer_report_question,
    explain_medical_report,
    extract_medical_data_local,
    get_ollama_status,
    is_ollama_available,
)
from .pdf_utils import ExtractedDocument, extract_document_details
from .rag_bridge import (
    delete_document_vectors,
    format_rag_results,
    resolve_kb_version,
    retrieve_chunks,
)
from .report_analyzer import (
    build_safety_redirect_message,
    classify_document,
    classify_safety_routing,
    extract_medical_terms,
)
from .retention import nightly_retention_loop
from .safety_guard import (
    build_safe_policy_fallback,
    sanitize_untrusted_text,
    validate_generated_output,
)
from .traceability import (
    OCR_VERIFY_THRESHOLD,
    cross_check_numbers,
    enrich_medication_traces,
    extract_source_numbers,
    extract_traceable_entities,
    find_source_span,
    normalize_extraction_source,
)

load_dotenv(Path(__file__).resolve().parents[3] / ".env")
logger = logging.getLogger(__name__)

try:
    from google import genai  # type: ignore
    from google.genai import types  # type: ignore
except ImportError:
    genai = None
    types = None

VISION_SERVICE_URL = os.environ.get("VISION_SERVICE_URL", "http://vision:8001")
EXTRACTION_SERVICE_URL = os.environ.get(
    "EXTRACTION_SERVICE_URL", "http://extraction:8002"
)
RAG_SERVICE_URL = os.environ.get("RAG_SERVICE_URL", "http://rag:8003")

ALLOWED_METHODS = ["GET", "POST", "PUT", "DELETE", "OPTIONS"]
ALLOWED_HEADERS = [
    "Content-Type",
    "Authorization",
    "X-Request-ID",
    "Accept",
    "X-Local-Admin-Secret",
]


def _normalize_profile_items(
    items: list[str], *, max_items: int = 50, max_len: int = 120
) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in items:
        val = str(raw).strip()
        if not val:
            continue
        if len(val) > max_len:
            raise ValueError(f"Each entry must be at most {max_len} characters.")
        key = val.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(val)
        if len(cleaned) > max_items:
            raise ValueError(f"Cannot store more than {max_items} entries per field.")
    return cleaned


def _validate_numeric_profile_field(
    value: str, *, field_label: str, min_val: float, max_val: float
) -> str:
    raw = value.strip()
    if not raw:
        return ""
    try:
        num = float(raw)
    except ValueError as exc:
        raise ValueError(f"{field_label} must be a valid number.") from exc
    if num < min_val or num > max_val:
        raise ValueError(f"{field_label} must be between {min_val:g} and {max_val:g}.")
    return str(int(num)) if num.is_integer() else f"{num:g}"


class UserProfilePayload(BaseModel):
    name: str = Field(default="", max_length=120)
    age: str = Field(default="", max_length=16)
    weight: str = Field(default="", max_length=16)
    allergies: list[str] = Field(default_factory=list)
    chronic_conditions: list[str] = Field(default_factory=list)
    current_medications: list[str] = Field(default_factory=list)
    pregnancy_flag: bool = False
    lactation_flag: bool = False

    @field_validator("name")
    @classmethod
    def _strip_name(cls, value: str) -> str:
        return value.strip()

    @field_validator("age")
    @classmethod
    def _validate_age(cls, value: str) -> str:
        return _validate_numeric_profile_field(
            value, field_label="Age", min_val=0, max_val=120
        )

    @field_validator("weight")
    @classmethod
    def _validate_weight(cls, value: str) -> str:
        return _validate_numeric_profile_field(
            value, field_label="Weight (kg)", min_val=0.5, max_val=500
        )

    @field_validator("allergies", "chronic_conditions", "current_medications")
    @classmethod
    def _validate_profile_lists(cls, value: list[str]) -> list[str]:
        return _normalize_profile_items(value)


def parse_allowed_origins(
    raw_origins: str | None = None,
    env: str | None = None,
) -> tuple[list[str], bool]:
    """
    Parse ALLOWED_ORIGINS into an explicit list.
    Refuses startup if wildcard '*' is present while ENV=production.
    Returns (origins, allow_credentials).
    """
    env_name = (
        (env if env is not None else os.environ.get("ENV", "development"))
        .strip()
        .lower()
    )
    raw = (
        raw_origins
        if raw_origins is not None
        else os.environ.get(
            "ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
        )
    )
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    has_wildcard = any("*" in origin for origin in origins)

    if env_name == "production" and (not origins or has_wildcard):
        raise RuntimeError(
            "ALLOWED_ORIGINS cannot be empty or contain '*' when ENV=production."
        )

    allow_credentials = bool(origins) and not has_wildcard
    return origins, allow_credentials


def _rate_limit_key(request: Request) -> str:
    if os.environ.get("TRUST_PROXY_HEADERS", "false").strip().lower() == "true":
        xff = request.headers.get("x-forwarded-for", "").strip()
        if xff:
            return xff.split(",")[0].strip()
    return get_remote_address(request)


def _limit_login() -> str:
    return os.environ.get("RATE_LIMIT_LOGIN", "10/minute")


def _limit_register() -> str:
    return os.environ.get("RATE_LIMIT_REGISTER", "5/minute")


def _limit_upload() -> str:
    return os.environ.get("RATE_LIMIT_UPLOAD", "10/minute")


def _limit_chat() -> str:
    return os.environ.get("RATE_LIMIT_CHAT", "20/minute")


limiter = Limiter(
    key_func=_rate_limit_key,
    storage_uri=os.environ.get("RATELIMIT_STORAGE_URI", "memory://"),
    headers_enabled=False,
)


def _parse_gemini_json(response_text: str) -> dict[str, Any]:
    fenced_json = re.search(
        r"```(?:\s*json)?\s*(.*?)\s*```",
        response_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    json_text = fenced_json.group(1) if fenced_json else response_text

    if not fenced_json:
        json_match = re.search(r"\{.*\}", response_text, flags=re.DOTALL)
        if json_match:
            json_text = json_match.group(0)

    data = json.loads(json_text.strip())
    if not isinstance(data, dict):
        raise TypeError("Model response must be a JSON object")
    return data


async def call_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    retries: int = 2,
    **kwargs: Any,
) -> httpx.Response:
    for attempt in range(retries + 1):
        try:
            resp = await client.request(method, url, **kwargs)
            resp.raise_for_status()
            return resp
        except httpx.HTTPError:
            if attempt == retries:
                raise
            await asyncio.sleep(2**attempt)
    raise RuntimeError("Unreachable")


async def _gather_rag_for_text(
    text: str,
    terms: list[str],
    top_k: int = 8,
) -> tuple[str, list[Any], list[Any]]:
    """Query local RAG using extracted medical terms + document snippets across pages."""
    raw_results: list[dict[str, Any]] = []

    lead_query = " ".join(terms[:8]) if terms else text[:400]
    primary_hits = await retrieve_chunks(
        query=lead_query,
        terms=terms,
        top_k=top_k,
        min_score=None,
    )
    raw_results.extend(primary_hits)

    if len(text) > 2000:
        tail_terms = terms[8:16]
        tail_query = " ".join(tail_terms) if tail_terms else text[-600:]
        tail_hits = await retrieve_chunks(
            query=tail_query,
            terms=tail_terms,
            top_k=4,
            min_score=None,
        )
        raw_results.extend(tail_hits)

    return format_rag_results(raw_results, report_text=text)


def _collect_safety_alerts(meds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    for med in meds:
        alerts.extend((med.get("safety") or {}).get("alerts", []))
    return alerts


def _parse_user_profile(
    profile_raw: str | None,
    saved_profile: dict[str, Any] | None = None,
) -> Any:
    from .safety.classifier import UserProfile, derive_age_band

    if profile_raw:
        try:
            raw_dict = json.loads(profile_raw)
            if isinstance(raw_dict, dict):
                age_band = raw_dict.get("age_band") or derive_age_band(
                    raw_dict.get("age")
                )
                return UserProfile(
                    allergies=list(raw_dict.get("allergies") or []),
                    chronic_conditions=list(raw_dict.get("chronic_conditions") or []),
                    current_medications=list(raw_dict.get("current_medications") or []),
                    age_band=age_band,
                    pregnancy_flag=bool(raw_dict.get("pregnancy_flag", False)),
                    lactation_flag=bool(raw_dict.get("lactation_flag", False)),
                )
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            logger.warning("Failed to parse user profile: %s", exc)
    if saved_profile:
        try:
            return UserProfile(
                allergies=list(saved_profile.get("allergies") or []),
                chronic_conditions=list(saved_profile.get("chronic_conditions") or []),
                current_medications=list(
                    saved_profile.get("current_medications") or []
                ),
                age_band=derive_age_band(saved_profile.get("age")),
                pregnancy_flag=bool(saved_profile.get("pregnancy_flag", False)),
                lactation_flag=bool(saved_profile.get("lactation_flag", False)),
            )
        except (ValueError, TypeError):
            pass
    return UserProfile()


class VerifyMedicationRequest(BaseModel):
    index: int = Field(..., ge=0)
    medicine_name: str | None = None
    dosage: str | None = None
    frequency: str | None = None


async def _call_with_supported_kwargs(fn: Any, /, **kwargs: Any) -> Any:
    """Invoke async `fn` passing only keyword arguments accepted by its signature."""
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    filtered = (
        kwargs if accepts_var_kw else {k: v for k, v in kwargs.items() if k in params}
    )
    return await fn(**filtered)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    validate_auth_config()
    validate_encryption_config()
    get_db().init_schema()

    retention_task: asyncio.Task[None] | None = None
    if os.environ.get("ENABLE_RETENTION_SCHEDULER", "false").strip().lower() == "true":
        retention_task = asyncio.create_task(
            nightly_retention_loop(delete_vectors_fn=delete_document_vectors)
        )
    try:
        yield
    finally:
        if retention_task is not None:
            retention_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await retention_task


def create_app() -> FastAPI:
    allowed_origins, allow_credentials = parse_allowed_origins()
    validate_auth_config()
    validate_encryption_config()

    is_prod = is_production_env()
    application = FastAPI(
        title="MediScript-AI Orchestration API",
        version="0.3.0",
        description=(
            "Authenticated, local-first educational backend orchestrating document OCR/VLM, "
            "medical RAG retrieval, D2 encrypted storage, and plain-English explanation."
        ),
        lifespan=lifespan,
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
    )

    application.state.limiter = limiter
    application.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    application.add_exception_handler(
        UploadValidationError, upload_validation_exception_handler
    )

    application.add_middleware(BodySizeLimitMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=allow_credentials,
        allow_methods=ALLOWED_METHODS,
        allow_headers=ALLOWED_HEADERS,
    )

    _register_routes(application)
    return application


CurrentUserDep = Annotated[AuthenticatedUser, Depends(get_current_user)]
DbDep = Annotated[Database, Depends(get_db)]
CacheDep = Annotated[DocumentCache, Depends(get_cache)]


def _register_routes(application: FastAPI) -> None:
    @application.get("/health", status_code=status.HTTP_200_OK)
    async def health_check() -> dict[str, Any]:
        ollama_info = await get_ollama_status()
        return {
            "service": "backend",
            "status": "healthy",
            "version": "0.3.0",
            "local_llm_default": os.environ.get("USE_LOCAL_LLM", "true").lower()
            == "true",
            "ollama": {
                "available": ollama_info["available"],
                "model": OLLAMA_MODEL,
                "vlm_model": OLLAMA_VLM_MODEL,
                "installed_models": ollama_info["models"],
            },
        }

    # ── Authentication Routes ──────────────────────────────────────
    @application.post("/api/v1/auth/register", status_code=status.HTTP_201_CREATED)
    @limiter.limit(_limit_register)
    async def register_user(
        request: Request,
        payload: RegisterRequest,
        response: Response,
        db: DbDep,
    ) -> dict[str, Any]:
        _ = request
        email = payload.email.strip().lower()
        if "@" not in email or "." not in email.split("@", 1)[-1]:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Please provide a valid email address.",
            )
        if db.get_user_by_email(email):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email already exists.",
            )

        pw_hash = hash_password(payload.password)
        user = db.create_user(email=email, password_hash=pw_hash, name=payload.name)
        db.upsert_profile(
            user["id"],
            {
                "name": payload.name.strip() or email.split("@")[0],
                "age": "",
                "weight": "",
                "allergies": [],
                "chronic_conditions": [],
                "current_medications": [],
                "pregnancy_flag": False,
                "lactation_flag": False,
            },
        )
        issue_session_cookies(response, db, user, request=request)
        logger.info("Registered user_id=%s", user["id"])
        return {"status": "registered", "user": user}

    @application.post("/api/v1/auth/login", status_code=status.HTTP_200_OK)
    @limiter.limit(_limit_login)
    async def login_user(
        request: Request,
        payload: LoginRequest,
        response: Response,
        db: DbDep,
    ) -> dict[str, Any]:
        _ = request
        user = db.get_user_by_email(payload.email)
        if not user or not verify_password(
            payload.password, str(user["password_hash"])
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email or password.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        issue_session_cookies(response, db, user, request=request)
        logger.info("User login succeeded user_id=%s", user["id"])
        return {
            "status": "authenticated",
            "user": {
                "id": user["id"],
                "email": user["email"],
                "name": user.get("name", ""),
                "role": user.get("role", "user"),
                "created_at": user.get("created_at", ""),
            },
        }

    @application.post("/api/v1/auth/refresh", status_code=status.HTTP_200_OK)
    async def refresh_session(
        request: Request,
        response: Response,
        db: DbDep,
    ) -> dict[str, Any]:
        raw_refresh = request.cookies.get(REFRESH_COOKIE_NAME)
        if not raw_refresh:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing refresh token.",
            )

        token_hash = hash_refresh_token(raw_refresh)
        record = db.get_refresh_token_by_hash(token_hash)
        if not record:
            clear_auth_cookies(response, request=request)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid refresh token.",
            )

        # Reuse detection: revoked refresh token presented again -> revoke family
        if record.get("revoked_at") is not None:
            db.revoke_token_family(str(record["family_id"]))
            clear_auth_cookies(response, request=request)
            logger.warning(
                "Refresh token reuse detected for user_id=%s family_id=%s; family revoked.",
                record["user_id"],
                record["family_id"],
            )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Refresh token has already been used or revoked.",
            )

        exp_raw = record["expires_at"]
        exp_dt = (
            exp_raw
            if isinstance(exp_raw, datetime)
            else datetime.fromisoformat(str(exp_raw))
        )
        if exp_dt.tzinfo is None:
            exp_dt = exp_dt.replace(tzinfo=UTC)
        if exp_dt <= datetime.now(UTC):
            db.revoke_refresh_token_by_hash(token_hash)
            clear_auth_cookies(response, request=request)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Refresh token expired.",
            )

        user = db.get_user_by_id(str(record["user_id"]))
        if not user:
            clear_auth_cookies(response, request=request)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="User account not found.",
            )

        new_raw_refresh = secrets.token_urlsafe(32)
        new_exp = datetime.now(UTC) + timedelta(days=get_refresh_token_days())
        db.rotate_refresh_token(
            old_token_id=str(record["id"]),
            user_id=str(user["id"]),
            family_id=str(record["family_id"]),
            new_token_hash=hash_refresh_token(new_raw_refresh),
            expires_at=new_exp,
        )
        new_access = create_access_token(
            user_id=str(user["id"]),
            email=str(user["email"]),
            role=str(user.get("role", "user")),
        )
        set_auth_cookies(
            response,
            access_token=new_access,
            refresh_token=new_raw_refresh,
            request=request,
        )
        return {
            "status": "refreshed",
            "user": {
                "id": user["id"],
                "email": user["email"],
                "name": user.get("name", ""),
                "role": user.get("role", "user"),
                "created_at": user.get("created_at", ""),
            },
        }

    @application.post("/api/v1/auth/logout", status_code=status.HTTP_200_OK)
    async def logout_user(
        request: Request,
        response: Response,
        db: DbDep,
    ) -> dict[str, str]:
        raw_refresh = request.cookies.get(REFRESH_COOKIE_NAME)
        if raw_refresh:
            db.revoke_refresh_token_by_hash(hash_refresh_token(raw_refresh))
        clear_auth_cookies(response, request=request)
        return {"status": "logged_out"}

    @application.post(
        "/api/v1/auth/admin/reset-password", status_code=status.HTTP_200_OK
    )
    async def admin_reset_password(
        request: Request,
        payload: AdminResetPasswordRequest,
        db: DbDep,
        x_local_admin_secret: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """
        Local-deployment admin password reset.
        Authorized either by an authenticated user with role=='admin' OR by
        LOCAL_ADMIN_RESET_SECRET in non-production local deployments.
        Never reads or accepts ADMIN_API_TOKEN (kept isolated from backend-api).
        """
        authorized = False
        local_secret = read_secret("LOCAL_ADMIN_RESET_SECRET")
        if (
            not is_production_env()
            and local_secret
            and x_local_admin_secret
            and hmac.compare_digest(
                x_local_admin_secret.encode("utf-8"),
                local_secret.encode("utf-8"),
            )
        ):
            authorized = True
        else:
            try:
                actor = get_current_user(request, db)
            except HTTPException:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Admin authentication required.",
                )
            if actor.role != "admin":
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Admin privileges required to reset passwords.",
                )
            authorized = True

        if not authorized:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Admin authentication required.",
            )

        target = db.get_user_by_email(payload.email)
        if not target:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="User not found.",
            )

        db.update_user_password(str(target["id"]), hash_password(payload.new_password))
        db.revoke_all_user_refresh_tokens(str(target["id"]))
        logger.warning("Admin password reset completed for user_id=%s", target["id"])
        return {"status": "password_reset", "user_id": target["id"]}

    # ── Authenticated User, Profile & Deletion Routes ──────────────
    @application.get("/api/v1/auth/me", status_code=status.HTTP_200_OK)
    async def get_auth_me(
        current_user: CurrentUserDep,
        db: DbDep,
    ) -> dict[str, Any]:
        return {
            "user": current_user.model_dump(),
            "profile": db.get_profile(current_user.id),
        }

    @application.get("/api/v1/me", status_code=status.HTTP_200_OK)
    async def get_me(
        current_user: CurrentUserDep,
        db: DbDep,
    ) -> dict[str, Any]:
        return {
            "user": current_user.model_dump(),
            "profile": db.get_profile(current_user.id),
            "documents": db.list_documents(current_user.id),
        }

    @application.delete("/api/v1/me", status_code=status.HTTP_200_OK)
    async def delete_me(
        request: Request,
        response: Response,
        current_user: CurrentUserDep,
        db: DbDep,
        cache: CacheDep,
    ) -> dict[str, Any]:
        doc_ids = db.list_user_document_ids(current_user.id)
        for doc_id in doc_ids:
            cache.delete_document_cache(doc_id)
            await delete_document_vectors(doc_id)
        db.delete_user(current_user.id)
        clear_auth_cookies(response, request=request)
        logger.info("Deleted account and all D2 data for user_id=%s", current_user.id)
        return {"status": "account_deleted", "deleted_documents": len(doc_ids)}

    @application.get("/api/v1/profile", status_code=status.HTTP_200_OK)
    async def get_profile_endpoint(
        current_user: CurrentUserDep,
        db: DbDep,
    ) -> dict[str, Any]:
        return {"profile": db.get_profile(current_user.id)}

    @application.put("/api/v1/profile", status_code=status.HTTP_200_OK)
    async def update_profile_endpoint(
        payload: UserProfilePayload,
        current_user: CurrentUserDep,
        db: DbDep,
    ) -> dict[str, Any]:
        saved = db.upsert_profile(current_user.id, payload.model_dump())
        return {"status": "saved", "profile": saved}

    @application.get("/api/v1/documents", status_code=status.HTTP_200_OK)
    async def list_documents_endpoint(
        current_user: CurrentUserDep,
        db: DbDep,
    ) -> dict[str, Any]:
        docs = db.list_documents(current_user.id)
        return {"documents": docs}

    @application.get("/api/v1/documents/{doc_id}", status_code=status.HTTP_200_OK)
    async def get_document_endpoint(
        doc_id: str,
        current_user: CurrentUserDep,
        db: DbDep,
    ) -> dict[str, Any]:
        doc = db.get_document(doc_id, current_user.id)
        if not doc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found.",
            )
        chats = db.list_chat_messages(current_user.id, document_id=doc_id)
        return {"document": doc, "chat_history": chats}

    @application.delete("/api/v1/documents/{doc_id}", status_code=status.HTTP_200_OK)
    async def delete_document_endpoint(
        doc_id: str,
        current_user: CurrentUserDep,
        db: DbDep,
        cache: CacheDep,
    ) -> dict[str, Any]:
        deleted = db.delete_document(doc_id, current_user.id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found.",
            )
        cache_removed = cache.delete_document_cache(doc_id)
        vectors_removed = await delete_document_vectors(doc_id)
        logger.info(
            "Deleted document_id=%s for user_id=%s cache_removed=%d vectors_removed=%d",
            doc_id,
            current_user.id,
            cache_removed,
            vectors_removed,
        )
        return {
            "status": "deleted",
            "document_id": doc_id,
            "cache_entries_removed": cache_removed,
            "vector_chunks_removed": vectors_removed,
        }

    @application.get("/api/v1/safety-metadata", status_code=status.HTTP_200_OK)
    async def safety_metadata_endpoint() -> dict[str, Any]:
        from .safety.classifier import get_interaction_db_stats

        db_stats = get_interaction_db_stats()
        return {
            "prompt_version": PROMPT_VERSION,
            "ocr_verify_threshold": OCR_VERIFY_THRESHOLD,
            "interaction_db": db_stats,
            "is_exhaustive": False,
        }

    async def _recheck_document_medications(
        doc_id: str,
        user_id: str,
        meds: list[dict[str, Any]],
        db: Database,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        from .safety.classifier import process_safety, resolve_brand_to_generic

        normalized_meds: list[dict[str, Any]] = []
        for med in meds:
            item = dict(med)
            raw_name = str(item.get("medicine_name") or item.get("generic_name") or "")
            if raw_name:
                resolved = resolve_brand_to_generic(raw_name)
                if resolved and (
                    not item.get("generic_name")
                    or str(item.get("generic_name")).lower() == raw_name.lower()
                ):
                    item["generic_name"] = resolved
            normalized_meds.append(item)

        saved_profile = db.get_profile(user_id)
        user_profile = _parse_user_profile(None, saved_profile)
        async with httpx.AsyncClient(timeout=5.0) as client:
            rechecked_meds = await process_safety(client, normalized_meds, user_profile)

        rechecked_alerts = _collect_safety_alerts(rechecked_meds)
        db.update_document_medications(
            doc_id, user_id, rechecked_meds, rechecked_alerts
        )
        return rechecked_meds, rechecked_alerts

    @application.post(
        "/api/v1/documents/{doc_id}/verify-medication",
        status_code=status.HTTP_200_OK,
    )
    async def verify_medication_endpoint(
        doc_id: str,
        req: VerifyMedicationRequest,
        current_user: CurrentUserDep,
        db: DbDep,
    ) -> dict[str, Any]:
        from .safety.classifier import resolve_brand_to_generic

        doc = db.get_document(doc_id, current_user.id)
        if not doc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found.",
            )
        meds = list(doc.get("medications") or [])
        if req.index >= len(meds):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Medication item not found.",
            )
        target = dict(meds[req.index])
        if req.medicine_name is not None and req.medicine_name.strip():
            cleaned_name = req.medicine_name.strip()
            target["medicine_name"] = cleaned_name
            target["generic_name"] = resolve_brand_to_generic(cleaned_name)
        if req.dosage is not None:
            target["dosage"] = req.dosage.strip()
        if req.frequency is not None:
            target["frequency"] = req.frequency.strip()
        target["manually_verified"] = True
        target["needs_review"] = False
        target["needs_verification"] = False
        target["verification_prompt"] = None
        target["confidence"] = max(float(target.get("confidence", 0.0) or 0.0), 1.0)
        meds[req.index] = target

        rechecked_meds, rechecked_alerts = await _recheck_document_medications(
            doc_id, current_user.id, meds, db
        )
        return {
            "status": "verified",
            "document_id": doc_id,
            "medications": rechecked_meds,
            "safety_alerts": rechecked_alerts,
        }

    @application.post(
        "/api/v1/documents/{doc_id}/recheck-safety",
        status_code=status.HTTP_200_OK,
    )
    async def recheck_safety_endpoint(
        doc_id: str,
        current_user: CurrentUserDep,
        db: DbDep,
    ) -> dict[str, Any]:
        doc = db.get_document(doc_id, current_user.id)
        if not doc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found.",
            )
        meds = list(doc.get("medications") or [])
        rechecked_meds, rechecked_alerts = await _recheck_document_medications(
            doc_id, current_user.id, meds, db
        )
        return {
            "status": "rechecked",
            "document_id": doc_id,
            "medications": rechecked_meds,
            "safety_alerts": rechecked_alerts,
        }

    # ── Protected Document Processing & Chat Routes ────────────────
    @application.post("/api/v1/explain-report", response_model=ReportExplainResponse)
    @limiter.limit(_limit_upload)
    async def explain_report_endpoint(
        request: Request,
        current_user: CurrentUserDep,
        db: DbDep,
        cache: CacheDep,
        file: UploadFile | None = None,
        report_text: str | None = Form(None),
        doc_type: str | None = Form(None),
        profile: str | None = Form(None),
        use_vlm: bool = Form(True),
    ) -> ReportExplainResponse:
        _ = request
        timeout_seconds = get_request_timeout_seconds()

        async def _run() -> ReportExplainResponse:
            doc_info: ExtractedDocument | None = None
            if file is not None:
                file_bytes = await read_upload_limited(file)
                doc_info = await asyncio.to_thread(
                    extract_document_details,
                    file_bytes=file_bytes,
                    filename=file.filename or "",
                    content_type=file.content_type or "",
                    prefer_vlm=use_vlm,
                    allow_plain_text=True,
                )

            extracted_text = doc_info.text if doc_info else ""
            if not extracted_text and report_text:
                extracted_text = report_text.strip()
                doc_info = ExtractedDocument(
                    text=extracted_text,
                    page_count=1,
                    extraction_method="pasted_text",
                    confidence=1.0,
                )

            if not extracted_text or doc_info is None:
                raise UploadValidationError(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    "NO_READABLE_TEXT",
                    "No readable text found. Upload a valid PDF/image/text file or paste report text.",
                )

            detected_category = classify_document(extracted_text, user_hint=doc_type)
            terms = extract_medical_terms(extracted_text)
            extraction_src = normalize_extraction_source(
                doc_info.extraction_method, doc_info.vlm_used
            )
            extracted_traces = extract_traceable_entities(
                extracted_text,
                ocr_words=doc_info.ocr_words,
                extraction_method=doc_info.extraction_method,
                vlm_used=doc_info.vlm_used,
                base_confidence=doc_info.confidence,
            )

            rag_context, retrieved_sources, glossary_terms = await _gather_rag_for_text(
                extracted_text, terms=terms, top_k=10
            )
            safe_sources = sanitize_returned_citations(
                retrieved_sources, retrieved_sources
            )
            kb_version = resolve_kb_version(safe_sources)

            san_doc = sanitize_untrusted_text(
                extracted_text, source_kind="explain_report_document"
            )
            san_rag = sanitize_untrusted_text(
                rag_context, source_kind="explain_report_rag"
            )

            medications: list[dict[str, Any]] = []
            diagnoses: list[str] = []
            safety_alerts: list[dict[str, Any]] = []

            if detected_category == DocumentCategory.PRESCRIPTION.value:
                try:
                    structured = await extract_medical_data_local(
                        san_doc.sanitized_text
                    )
                    raw_meds = structured.get("medications") or []
                    diagnoses = [str(d) for d in (structured.get("diagnoses") or [])]

                    from .safety.classifier import (
                        process_safety,
                        resolve_brand_to_generic,
                    )

                    saved_profile = db.get_profile(current_user.id)
                    user_profile = _parse_user_profile(profile, saved_profile)
                    formatted_meds = [
                        {
                            "medicine_name": m.get("medicine_name", "Unknown"),
                            "generic_name": resolve_brand_to_generic(
                                str(m.get("medicine_name") or "")
                            )
                            or m.get("medicine_name"),
                            "dosage": m.get("dosage", ""),
                            "frequency": m.get("frequency", ""),
                            "duration": m.get("duration", ""),
                            "instructions": m.get("instructions", ""),
                            "confidence": float(m.get("confidence", 0.8) or 0.8),
                            "rag_context": "",
                        }
                        for m in raw_meds
                        if isinstance(m, dict)
                    ]
                    traced_meds = enrich_medication_traces(
                        formatted_meds,
                        extracted_text,
                        ocr_words=doc_info.ocr_words,
                        extraction_method=doc_info.extraction_method,
                        vlm_used=doc_info.vlm_used,
                        base_confidence=doc_info.confidence,
                    )
                    async with httpx.AsyncClient(timeout=5.0) as client:
                        medications = await process_safety(
                            client, traced_meds, user_profile
                        )

                    for med in medications:
                        safety_alerts.extend(
                            (med.get("safety") or {}).get("alerts", [])
                        )
                        if (
                            not med.get("excluded_from_interactions")
                            and not med.get("rag_context")
                            and med.get("medicine_name")
                        ):
                            med_hits = await retrieve_chunks(
                                query=str(med["medicine_name"]),
                                terms=[str(med["medicine_name"])],
                                top_k=2,
                                min_score=None,
                            )
                            if med_hits:
                                med["rag_context"] = str(med_hits[0].get("text", ""))[
                                    :360
                                ]
                except (
                    httpx.HTTPError,
                    ValueError,
                    TypeError,
                    json.JSONDecodeError,
                ) as exc:
                    logger.warning("Optional medication structuring skipped: %s", exc)

            try:
                llm_result = await _call_with_supported_kwargs(
                    explain_medical_report,
                    report_text=san_doc.sanitized_text,
                    rag_context=san_rag.sanitized_text,
                    document_type=detected_category,
                    retrieved_chunks=safe_sources,
                    kb_version=kb_version,
                    ocr_words=doc_info.ocr_words,
                    extraction_source=extraction_src,
                    vlm_used=doc_info.vlm_used,
                )
            except (httpx.HTTPError, ValueError, RuntimeError) as exc:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Local Ollama explanation failed: {exc!s}. Ensure Ollama is running with '{OLLAMA_MODEL}'.",
                ) from exc

            async def _regen_explanation(allowed: list[str]) -> str:
                regen = await _call_with_supported_kwargs(
                    explain_medical_report,
                    report_text=san_doc.sanitized_text,
                    rag_context=san_rag.sanitized_text,
                    document_type=detected_category,
                    strict_allowed_ids=allowed,
                    retrieved_chunks=safe_sources,
                    kb_version=kb_version,
                    ocr_words=doc_info.ocr_words,
                    extraction_source=extraction_src,
                    vlm_used=doc_info.vlm_used,
                )
                return str(regen.get("explanation") or "")

            (
                verified_explanation,
                citation_downgraded,
                _,
            ) = await enforce_citation_integrity_async(
                str(llm_result.get("explanation") or ""),
                safe_sources,
                regenerate_fn=_regen_explanation,
                glossary_terms=glossary_terms,
            )

            allowed_urls = [c.source_url for c in safe_sources if c.source_url]
            contract_error = bool(llm_result.get("output_contract_error", False))
            post_check = validate_generated_output(
                verified_explanation,
                report_text=extracted_text,
                rag_text=rag_context,
                allowed_urls=allowed_urls,
            )
            if not post_check.passed:
                regenerated_policy_ok = False
                try:
                    retry_text = await _regen_explanation(
                        [c.chunk_id for c in safe_sources if c.chunk_id]
                    )
                    recheck_policy = validate_generated_output(
                        retry_text,
                        report_text=extracted_text,
                        rag_text=rag_context,
                        allowed_urls=allowed_urls,
                    )
                    if recheck_policy.passed:
                        verified_explanation = retry_text
                        regenerated_policy_ok = True
                except (httpx.HTTPError, ValueError, RuntimeError):
                    pass
                if not regenerated_policy_ok:
                    verified_explanation = build_safe_policy_fallback(extracted_text)
                    contract_error = True

            # Deterministic cross-check on clinical numbers outside citation tags
            verified_explanation, num_warnings = cross_check_numbers(
                verified_explanation, extracted_text
            )

            raw_report_says = llm_result.get("report_says") or []
            if raw_report_says:
                report_says = [
                    ReportStatement.model_validate(item) for item in raw_report_says
                ]
            else:
                report_says = [
                    ReportStatement(
                        statement=ln.strip()[:240],
                        source_label="from_report",
                        source_span=find_source_span(
                            extracted_text,
                            ln.strip()[:120],
                            ocr_words=doc_info.ocr_words,
                            extraction_source=extraction_src,
                            vlm_derived=doc_info.vlm_used,
                        ),
                    )
                    for ln in extracted_text.splitlines()[:4]
                    if ln.strip() and not ln.strip().startswith("--- Page")
                ]

            raw_general_context = llm_result.get("general_context") or []
            if raw_general_context:
                general_context = [
                    CitedContextStatement.model_validate(item)
                    for item in raw_general_context
                ]
            else:
                general_context = [
                    CitedContextStatement(
                        statement=chunk.content[:220].strip(),
                        source_label="from_verified_sources",
                        chunk_id=chunk.chunk_id,
                        source_title=chunk.source_title,
                        source_url=chunk.source_url,
                    )
                    for chunk in safe_sources[:3]
                    if chunk.chunk_id
                ]

            uncertainties = [
                str(u)
                for u in (llm_result.get("uncertainties") or [])
                if str(u).strip()
            ]
            uncertainties.extend(num_warnings)
            not_found = [
                str(n)
                for n in (llm_result.get("not_found_in_sources") or [])
                if str(n).strip()
            ]
            questions = [
                str(q)
                for q in (llm_result.get("questions_for_doctor") or [])
                if str(q).strip()
            ] or [
                "Could you explain what these measurements or findings mean for my care plan?",
                "Are any follow-up tests or prescription clarifications needed?",
            ]
            injection_flagged = bool(
                doc_info.hidden_text_filtered
                or san_doc.injection_detected
                or san_rag.injection_detected
                or llm_result.get("injection_detected")
            )

            saved_doc = db.create_document(
                user_id=current_user.id,
                document_type=detected_category,
                extraction_method=doc_info.extraction_method,
                page_count=doc_info.page_count,
                extracted_text=extracted_text,
                explanation=verified_explanation,
                medications=medications,
                diagnoses=diagnoses,
                safety_alerts=safety_alerts,
                glossary_terms=[g.model_dump() for g in glossary_terms],
                retrieved_sources=[s.model_dump() for s in safe_sources],
                source_label="local_ollama_rag",
            )
            cache.set_doc_entry(
                saved_doc["id"],
                {
                    "document_id": saved_doc["id"],
                    "document_type": detected_category,
                    "page_count": doc_info.page_count,
                },
            )
            logger.info(
                "Explained document_id=%s user_id=%s category=%s pages=%d kb_version=%s downgraded=%s contract_err=%s",
                saved_doc["id"],
                current_user.id,
                detected_category,
                doc_info.page_count,
                kb_version,
                citation_downgraded,
                contract_error,
            )

            preview = extracted_text[:350] + (
                "..." if len(extracted_text) > 350 else ""
            )
            return ReportExplainResponse(
                status="success",
                document_id=saved_doc["id"],
                kb_version=kb_version,
                prompt_version=str(llm_result.get("prompt_version") or PROMPT_VERSION),
                source="local_ollama_rag",
                model=llm_result["model"],
                document_type=DocumentCategory(detected_category),
                extraction_method=doc_info.extraction_method,
                page_count=doc_info.page_count,
                ocr_confidence=round(float(doc_info.confidence), 4),
                vlm_used=doc_info.vlm_used,
                text_preview=preview,
                extracted_text=extracted_text,
                explanation=verified_explanation,
                report_says=report_says,
                general_context=general_context,
                not_found_in_sources=not_found,
                uncertainties=uncertainties,
                questions_for_doctor=questions,
                extracted_traces=extracted_traces,
                numeric_cross_check_warnings=num_warnings,
                injection_detected=injection_flagged,
                output_contract_error=contract_error,
                glossary_terms=glossary_terms,
                retrieved_sources=safe_sources,
                medications=medications,
                diagnoses=diagnoses,
                safety_alerts=safety_alerts,
                citation_integrity_downgraded=citation_downgraded,
                disclaimer=llm_result["disclaimer"],
            )

        try:
            return await asyncio.wait_for(_run(), timeout=timeout_seconds)
        except TimeoutError as exc:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=f"Document processing exceeded {timeout_seconds}s timeout and was cancelled.",
            ) from exc

    @application.post("/api/v1/chat", response_model=ReportChatResponse)
    @limiter.limit(_limit_chat)
    async def report_chat_endpoint(
        request: Request,
        req: ReportChatRequest,
        current_user: CurrentUserDep,
        db: DbDep,
    ) -> ReportChatResponse:
        _ = request
        question = req.question.strip()
        safety_tier, routing_category = classify_safety_routing(
            question, has_report_context=bool(req.report_text.strip())
        )
        # Log ONLY routing category & metadata, never raw user message text (Phase 4.5)
        logger.info(
            "Chat triage routing_category=%s safety_tier=%s has_doc=%s",
            routing_category,
            safety_tier.value,
            bool(req.document_id),
        )

        doc_id = req.document_id
        if doc_id and not db.get_document(doc_id, current_user.id):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Referenced document not found.",
            )

        if safety_tier == SafetyTier.SAFETY_GUIDANCE_REDIRECT:
            answer = build_safety_redirect_message(
                question, routing_category=routing_category
            )
            db.create_chat_message(
                user_id=current_user.id,
                document_id=doc_id,
                role="user",
                content=question,
                safety_tier=safety_tier.value,
            )
            db.create_chat_message(
                user_id=current_user.id,
                document_id=doc_id,
                role="assistant",
                content=answer,
                safety_tier=safety_tier.value,
            )
            return ReportChatResponse(
                status="success",
                model=OLLAMA_MODEL,
                prompt_version=PROMPT_VERSION,
                safety_tier=SafetyTier.SAFETY_GUIDANCE_REDIRECT,
                routing_category=routing_category,
                answer=answer,
                retrieved_sources=[],
                injection_detected=(routing_category == "prompt_injection_blocked"),
                medical_disclaimer=MEDICAL_DISCLAIMER,
            )

        san_chat_doc = sanitize_untrusted_text(
            req.report_text, source_kind="chat_report_context"
        )
        q_terms = extract_medical_terms(question, max_terms=8)
        raw_hits = await retrieve_chunks(
            query=question,
            terms=q_terms,
            top_k=5,
            min_score=None,
        )
        rag_context, retrieved_sources, _ = format_rag_results(
            raw_hits, report_text=req.report_text
        )
        san_chat_rag = sanitize_untrusted_text(
            rag_context, source_kind="chat_rag_context"
        )
        safe_sources = sanitize_returned_citations(retrieved_sources, retrieved_sources)
        kb_version = resolve_kb_version(safe_sources)
        allowed_urls = [c.source_url for c in safe_sources if c.source_url]

        try:
            answer = await asyncio.wait_for(
                _call_with_supported_kwargs(
                    answer_report_question,
                    question=question,
                    report_text=san_chat_doc.sanitized_text,
                    rag_context=san_chat_rag.sanitized_text,
                    safety_tier=safety_tier.value,
                    history=[m.model_dump() for m in req.history],
                    allowed_urls=allowed_urls,
                ),
                timeout=get_request_timeout_seconds(),
            )
        except TimeoutError as exc:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Chat processing timed out and was cancelled.",
            ) from exc
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Local Ollama chat failed: {exc!s}. Ensure Ollama is running.",
            ) from exc

        async def _regen_chat(allowed: list[str]) -> str:
            return await asyncio.wait_for(
                _call_with_supported_kwargs(
                    answer_report_question,
                    question=question,
                    report_text=san_chat_doc.sanitized_text,
                    rag_context=san_chat_rag.sanitized_text,
                    safety_tier=safety_tier.value,
                    history=[m.model_dump() for m in req.history],
                    strict_allowed_ids=allowed,
                    allowed_urls=allowed_urls,
                ),
                timeout=get_request_timeout_seconds(),
            )

        (
            verified_answer,
            citation_downgraded,
            _,
        ) = await enforce_citation_integrity_async(
            answer, safe_sources, regenerate_fn=_regen_chat
        )

        post_chat = validate_generated_output(
            verified_answer,
            report_text=req.report_text,
            rag_text=rag_context,
            allowed_urls=allowed_urls,
        )
        if not post_chat.passed:
            verified_answer = build_safe_policy_fallback(req.report_text)

        verified_answer, _ = cross_check_numbers(
            verified_answer,
            req.report_text,
            extra_allowed_numbers=extract_source_numbers(rag_context),
        )

        db.create_chat_message(
            user_id=current_user.id,
            document_id=doc_id,
            role="user",
            content=question,
            safety_tier=safety_tier.value,
        )
        db.create_chat_message(
            user_id=current_user.id,
            document_id=doc_id,
            role="assistant",
            content=verified_answer,
            safety_tier=safety_tier.value,
            retrieved_sources=[s.model_dump() for s in safe_sources],
        )

        return ReportChatResponse(
            status="success",
            model=OLLAMA_MODEL,
            kb_version=kb_version,
            prompt_version=PROMPT_VERSION,
            safety_tier=safety_tier,
            routing_category=routing_category,
            answer=verified_answer,
            retrieved_sources=safe_sources,
            citation_integrity_downgraded=citation_downgraded,
            injection_detected=(
                san_chat_doc.injection_detected or san_chat_rag.injection_detected
            ),
            medical_disclaimer=MEDICAL_DISCLAIMER,
        )

    @application.post("/api/v1/extract", status_code=status.HTTP_200_OK)
    @limiter.limit(_limit_upload)
    async def extract_prescription(
        request: Request,
        file: UploadFile,
        current_user: CurrentUserDep,
        db: DbDep,
        cache: CacheDep,
        profile: str | None = Form(None),
        use_vlm: bool = Form(True),
        gemini_consent: bool = Form(False),
    ) -> Any:
        _ = request
        timeout_seconds = get_request_timeout_seconds()
        use_local = os.environ.get("USE_LOCAL_LLM", "true").lower() == "true"
        use_legacy_gemini = (
            os.environ.get("USE_LEGACY_GEMINI", "false").lower() == "true"
        )
        image_bytes = await read_upload_limited(file)
        validated_kind = validate_upload_bytes(
            image_bytes,
            allow_plain_text=False,
            filename=file.filename or "",
        )

        async def _run_extract() -> Any:
            if use_legacy_gemini and not use_local:
                if not gemini_consent:
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail="Explicit per-request consent (gemini_consent=true) is required before sending documents to Google Gemini.",
                    )
                mime_map = {
                    "pdf": "application/pdf",
                    "png": "image/png",
                    "jpeg": "image/jpeg",
                }
                return await _extract_legacy_gemini(
                    mime_map.get(validated_kind, "image/jpeg"), image_bytes
                )

            if use_local:
                doc_info = await asyncio.to_thread(
                    extract_document_details,
                    file_bytes=image_bytes,
                    filename=file.filename or "",
                    content_type=file.content_type or "",
                    prefer_vlm=use_vlm,
                    allow_plain_text=False,
                )
                if not doc_info.text:
                    raise UploadValidationError(
                        status.HTTP_422_UNPROCESSABLE_CONTENT,
                        "NO_READABLE_TEXT",
                        "Could not extract readable text from the uploaded document.",
                    )
                if not await is_ollama_available():
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail="Local Ollama server is not reachable on localhost:11434.",
                    )
                try:
                    extracted = await extract_medical_data_local(doc_info.text)
                except (httpx.HTTPError, ValueError, json.JSONDecodeError) as exc:
                    raise HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail=f"Local Gemma extraction failed: {exc!s}",
                    ) from exc

                from .safety.classifier import process_safety, resolve_brand_to_generic

                saved_profile = db.get_profile(current_user.id)
                user_profile = _parse_user_profile(profile, saved_profile)
                raw_meds = extracted.get("medications") or []
                formatted_meds = []
                for m in raw_meds:
                    if not isinstance(m, dict):
                        continue
                    med_name = str(m.get("medicine_name") or "Unknown")
                    formatted_meds.append(
                        {
                            "medicine_name": med_name,
                            "generic_name": resolve_brand_to_generic(med_name)
                            or med_name,
                            "dosage": str(m.get("dosage") or ""),
                            "frequency": str(m.get("frequency") or ""),
                            "duration": str(m.get("duration") or ""),
                            "instructions": str(m.get("instructions") or ""),
                            "confidence": float(m.get("confidence", 0.8) or 0.8),
                            "rag_context": "",
                        }
                    )

                traced_meds = enrich_medication_traces(
                    formatted_meds,
                    doc_info.text,
                    ocr_words=doc_info.ocr_words,
                    extraction_method=doc_info.extraction_method,
                    vlm_used=doc_info.vlm_used,
                    base_confidence=doc_info.confidence,
                )
                extracted_traces = extract_traceable_entities(
                    doc_info.text,
                    ocr_words=doc_info.ocr_words,
                    extraction_method=doc_info.extraction_method,
                    vlm_used=doc_info.vlm_used,
                    base_confidence=doc_info.confidence,
                )

                async with httpx.AsyncClient(timeout=5.0) as client:
                    enriched_meds = await process_safety(
                        client, traced_meds, user_profile
                    )

                for med in enriched_meds:
                    if (
                        not med.get("excluded_from_interactions")
                        and not med.get("rag_context")
                        and med.get("medicine_name")
                    ):
                        hits = await retrieve_chunks(
                            query=str(med["medicine_name"]),
                            terms=[str(med["medicine_name"])],
                            top_k=1,
                            min_score=None,
                        )
                        if hits:
                            med["rag_context"] = str(hits[0].get("text", ""))[:360]

                safety_alerts = _collect_safety_alerts(enriched_meds)
                diagnoses = [str(d) for d in (extracted.get("diagnoses") or [])]
                saved_doc = db.create_document(
                    user_id=current_user.id,
                    document_type=DocumentCategory.PRESCRIPTION.value,
                    extraction_method=doc_info.extraction_method,
                    page_count=doc_info.page_count,
                    extracted_text=doc_info.text,
                    explanation="",
                    medications=enriched_meds,
                    diagnoses=diagnoses,
                    safety_alerts=safety_alerts,
                    source_label="local_ollama",
                )
                cache.set_doc_entry(
                    saved_doc["id"],
                    {
                        "document_id": saved_doc["id"],
                        "document_type": DocumentCategory.PRESCRIPTION.value,
                    },
                )
                return {
                    "document_id": saved_doc["id"],
                    "medications": enriched_meds,
                    "diagnoses": diagnoses,
                    "safety_alerts": safety_alerts,
                    "general_notes": str(extracted.get("general_notes") or ""),
                    "extracted_text": doc_info.text,
                    "extracted_traces": [t.model_dump() for t in extracted_traces],
                    "ocr_confidence": round(float(doc_info.confidence), 4),
                    "vlm_used": doc_info.vlm_used,
                    "extraction_source": normalize_extraction_source(
                        doc_info.extraction_method, doc_info.vlm_used
                    ),
                    "status": "success",
                    "source": f"local_ollama ({doc_info.extraction_method} + {OLLAMA_MODEL})",
                    "pipeline_status": {
                        "vision": doc_info.extraction_method,
                        "extraction": OLLAMA_MODEL,
                        "rag": "local_faiss",
                        "safety": "3_tier",
                    },
                }

            # Microservice pipeline (when USE_LOCAL_LLM=false and USE_LEGACY_GEMINI=false)
            pipeline_status = {
                "vision": "pending",
                "extraction": "pending",
                "rag": "pending",
                "safety": "pending",
            }
            auth_headers = internal_auth_headers()
            mime_map = {
                "pdf": "application/pdf",
                "png": "image/png",
                "jpeg": "image/jpeg",
            }
            safe_name = f"document.{'pdf' if validated_kind == 'pdf' else 'png' if validated_kind == 'png' else 'jpg'}"
            timeout = httpx.Timeout(20.0, connect=5.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                try:
                    files = {
                        "file": (
                            safe_name,
                            image_bytes,
                            mime_map.get(validated_kind, "application/octet-stream"),
                        )
                    }
                    vision_resp = await call_with_retry(
                        client,
                        "POST",
                        f"{VISION_SERVICE_URL}/ocr",
                        files=files,
                        headers=auth_headers,
                        retries=1,
                    )
                    vision_data = vision_resp.json()
                    pipeline_status["vision"] = "ok"
                except httpx.HTTPError as exc:
                    pipeline_status["vision"] = "failed"
                    raise HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail=f"Vision service failed: {exc!s}",
                    ) from exc

                try:
                    extract_resp = await call_with_retry(
                        client,
                        "POST",
                        f"{EXTRACTION_SERVICE_URL}/extract",
                        json=vision_data,
                        headers=auth_headers,
                        retries=1,
                    )
                    extraction_data = extract_resp.json()
                    pipeline_status["extraction"] = "ok"
                except httpx.HTTPError as exc:
                    pipeline_status["extraction"] = "failed"
                    raise HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail=f"Extraction service failed: {exc!s}",
                    ) from exc

                from .safety.classifier import process_safety

                saved_profile = db.get_profile(current_user.id)
                user_profile = _parse_user_profile(profile, saved_profile)
                medications = extraction_data.get("medications", [])
                formatted_meds = [
                    {
                        "medicine_name": m.get("name_normalized") or m.get("name_raw"),
                        "generic_name": m.get("generic_name"),
                        "dosage": (m.get("dosage") or {}).get("raw", ""),
                        "dosage_parsed": m.get("dosage"),
                        "frequency": (m.get("dosage") or {}).get("raw", ""),
                        "duration": str(
                            (m.get("dosage") or {}).get("duration_days", "")
                        ),
                        "instructions": "",
                        "confidence": m.get("confidence", 0.0),
                        "needs_review": m.get("needs_review", False),
                        "needs_verification": m.get("needs_review", False),
                        "verification_prompt": m.get("verification_prompt"),
                        "source_span": m.get("source_span"),
                        "vlm_derived": m.get("vlm_derived", False),
                        "extraction_source": m.get("extraction_source", "easyocr"),
                        "rag_context": "",
                    }
                    for m in medications
                ]
                try:
                    enriched_meds = await process_safety(
                        client, formatted_meds, user_profile
                    )
                    pipeline_status["rag"] = "ok"
                    pipeline_status["safety"] = "ok"
                except (httpx.RequestError, ValueError, TypeError) as exc:
                    logger.warning("RAG/Safety failure: %s", exc)
                    enriched_meds = formatted_meds
                    pipeline_status["rag"] = "degraded"
                    pipeline_status["safety"] = "degraded"

                raw_ocr_text = "\n".join(
                    str(ln.get("text", ""))
                    for ln in (vision_data.get("lines") or [])
                    if ln.get("text")
                ).strip()
                safety_alerts = _collect_safety_alerts(enriched_meds)
                saved_doc = db.create_document(
                    user_id=current_user.id,
                    document_type=DocumentCategory.PRESCRIPTION.value,
                    extraction_method="pipeline_ocr",
                    page_count=int(vision_data.get("page_count", 1)),
                    extracted_text=raw_ocr_text,
                    medications=enriched_meds,
                    diagnoses=extraction_data.get("diagnoses", []),
                    safety_alerts=safety_alerts,
                    source_label="pipeline",
                )
                cache.set_doc_entry(
                    saved_doc["id"],
                    {
                        "document_id": saved_doc["id"],
                        "document_type": DocumentCategory.PRESCRIPTION.value,
                    },
                )
                return {
                    "document_id": saved_doc["id"],
                    "medications": enriched_meds,
                    "diagnoses": extraction_data.get("diagnoses", []),
                    "safety_alerts": safety_alerts,
                    "general_notes": extraction_data.get("general_notes", ""),
                    "pipeline_status": pipeline_status,
                    "status": "success",
                    "source": "pipeline",
                }

        try:
            return await asyncio.wait_for(_run_extract(), timeout=timeout_seconds)
        except TimeoutError as exc:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=f"Extraction exceeded {timeout_seconds}s timeout and was cancelled.",
            ) from exc


async def _extract_legacy_gemini(content_type: str | None, image_bytes: bytes) -> Any:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GEMINI_API_KEY is not configured.",
        )
    if genai is None or types is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Gemini SDK is unavailable.",
        )

    try:
        client = genai.Client(api_key=api_key)
        model_name = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")
        prompt = (
            "You are a medical data extraction AI. Read this prescription or clinical notes image. "
            "Extract the following information into a JSON object:\n"
            "1. 'medications': array with keys `medicine_name`, `dosage`, `frequency`, `duration`, `instructions`, `confidence`.\n"
            "2. 'diagnoses': array of strings.\n"
            "3. 'general_notes': string summary.\n"
            'Return ONLY valid JSON: { "medications": [], "diagnoses": [], "general_notes": "" }.'
        )
        image_part = types.Part.from_bytes(
            data=image_bytes,
            mime_type=content_type or "image/jpeg",
        )
        response = await client.aio.models.generate_content(
            model=model_name,
            contents=[image_part, prompt],
        )
        if not response.text:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Empty response returned from Gemini.",
            )
        data = _parse_gemini_json(response.text.strip())
        data["status"] = "success"
        data["source"] = "gemini"
        return data
    except (httpx.RequestError, ValueError, TypeError, RuntimeError) as exc:
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content={
                "error": f"Gemini API request failed: {exc!s}",
                "status": "failed",
            },
        )


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
