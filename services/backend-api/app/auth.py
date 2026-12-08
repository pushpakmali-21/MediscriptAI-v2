"""
Authentication, Argon2id password hashing, HttpOnly/Secure/SameSite=Lax cookies,
and refresh token rotation for MediScript-AI backend-api.
"""

from __future__ import annotations

import hashlib
import logging
import os
import secrets
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

import jwt
from argon2 import PasswordHasher, Type
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from fastapi import Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field

from services.common.auth import is_production_env, read_secret

from .database import Database, get_db

logger = logging.getLogger(__name__)

ACCESS_COOKIE_NAME = "access_token"
REFRESH_COOKIE_NAME = "refresh_token"

_PASSWORD_HASHER = PasswordHasher(
    time_cost=3,
    memory_cost=65536,
    parallelism=2,
    hash_len=32,
    salt_len=16,
    type=Type.ID,
)

_EPHEMERAL_JWT_SECRET: str | None = None


class AuthenticatedUser(BaseModel):
    id: str
    email: str
    name: str = ""
    role: str = "user"
    created_at: str = ""


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=8, max_length=128)
    name: str = Field(default="", max_length=120)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)


class AdminResetPasswordRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    new_password: str = Field(..., min_length=8, max_length=128)


def get_access_token_minutes() -> int:
    return int(os.environ.get("ACCESS_TOKEN_EXPIRE_MINUTES", "15"))


def get_refresh_token_days() -> int:
    return int(os.environ.get("REFRESH_TOKEN_EXPIRE_DAYS", "7"))


def is_cookie_secure(request: Request | None = None) -> bool:
    if is_production_env():
        return True
    explicit = os.environ.get("COOKIE_SECURE")
    if explicit is not None and explicit.strip() != "":
        return explicit.strip().lower() == "true"
    if request is not None:
        scheme = request.url.scheme.lower()
        if (
            scheme == "http"
            and os.environ.get("TRUST_PROXY_HEADERS", "false").strip().lower() == "true"
        ):
            forwarded_proto = (
                request.headers.get("x-forwarded-proto", "")
                .split(",")[0]
                .strip()
                .lower()
            )
            if forwarded_proto:
                scheme = forwarded_proto
        return scheme == "https"
    return True


def get_jwt_secret() -> str:
    global _EPHEMERAL_JWT_SECRET
    secret = read_secret("JWT_SECRET_KEY")
    if not secret:
        if is_production_env():
            raise RuntimeError("JWT_SECRET_KEY must be set when ENV=production.")
        if _EPHEMERAL_JWT_SECRET is None:
            logger.warning(
                "JWT_SECRET_KEY not set; using ephemeral development JWT secret."
            )
            _EPHEMERAL_JWT_SECRET = secrets.token_urlsafe(48)
        return _EPHEMERAL_JWT_SECRET
    if is_production_env() and len(secret.encode("utf-8")) < 32:
        raise RuntimeError(
            "JWT_SECRET_KEY must be at least 32 bytes when ENV=production."
        )
    return secret


def validate_auth_config() -> None:
    _ = get_jwt_secret()


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _PASSWORD_HASHER.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    """Verify plaintext password against an Argon2id hash."""
    try:
        return bool(_PASSWORD_HASHER.verify(password_hash, password))
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def hash_refresh_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def create_access_token(*, user_id: str, email: str, role: str = "user") -> str:
    now = datetime.now(UTC)
    exp = now + timedelta(minutes=get_access_token_minutes())
    payload = {
        "sub": user_id,
        "email": email,
        "role": role,
        "type": "access",
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
        "jti": secrets.token_hex(12),
    }
    return jwt.encode(payload, get_jwt_secret(), algorithm="HS256")


def decode_access_token(token: str) -> dict[str, Any]:
    try:
        payload = jwt.decode(token, get_jwt_secret(), algorithms=["HS256"])
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    if payload.get("type") != "access" or not payload.get("sub"):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token payload.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return payload


def set_auth_cookies(
    response: Response,
    *,
    access_token: str,
    refresh_token: str,
    request: Request | None = None,
) -> None:
    secure = is_cookie_secure(request)
    response.set_cookie(
        key=ACCESS_COOKIE_NAME,
        value=access_token,
        max_age=get_access_token_minutes() * 60,
        path="/",
        httponly=True,
        secure=secure,
        samesite="lax",
    )
    response.set_cookie(
        key=REFRESH_COOKIE_NAME,
        value=refresh_token,
        max_age=get_refresh_token_days() * 86400,
        path="/api/v1/auth",
        httponly=True,
        secure=secure,
        samesite="lax",
    )


def clear_auth_cookies(
    response: Response,
    request: Request | None = None,
) -> None:
    secure = is_cookie_secure(request)
    response.delete_cookie(
        key=ACCESS_COOKIE_NAME,
        path="/",
        httponly=True,
        secure=secure,
        samesite="lax",
    )
    response.delete_cookie(
        key=REFRESH_COOKIE_NAME,
        path="/api/v1/auth",
        httponly=True,
        secure=secure,
        samesite="lax",
    )


def _extract_access_token(request: Request) -> str | None:
    cookie_token = request.cookies.get(ACCESS_COOKIE_NAME)
    if cookie_token:
        return cookie_token.strip()
    auth_header = request.headers.get("Authorization", "")
    if auth_header:
        parts = auth_header.split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
    return None


def get_current_user(
    request: Request,
    db: Annotated[Database, Depends(get_db)],
) -> AuthenticatedUser:
    """FastAPI dependency validating short-lived access token and returning the active user."""
    token = _extract_access_token(request)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload = decode_access_token(token)
    user_row = db.get_user_by_id(str(payload["sub"]))
    if not user_row:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found or deleted.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return AuthenticatedUser(
        id=str(user_row["id"]),
        email=str(user_row["email"]),
        name=str(user_row.get("name", "")),
        role=str(user_row.get("role", "user")),
        created_at=str(user_row.get("created_at", "")),
    )


def issue_session_cookies(
    response: Response,
    db: Database,
    user: dict[str, Any],
    request: Request | None = None,
) -> None:
    """Create a fresh access JWT + refresh token family and attach HttpOnly cookies."""
    access_token = create_access_token(
        user_id=str(user["id"]),
        email=str(user["email"]),
        role=str(user.get("role", "user")),
    )
    raw_refresh = secrets.token_urlsafe(32)
    family_id = str(secrets.token_hex(16))
    # Format family_id as valid UUID string
    family_uuid = f"{family_id[:8]}-{family_id[8:12]}-{family_id[12:16]}-{family_id[16:20]}-{family_id[20:32]}"
    exp = datetime.now(UTC) + timedelta(days=get_refresh_token_days())
    db.create_refresh_token(
        user_id=str(user["id"]),
        token_hash=hash_refresh_token(raw_refresh),
        family_id=family_uuid,
        expires_at=exp,
    )
    set_auth_cookies(
        response,
        access_token=access_token,
        refresh_token=raw_refresh,
        request=request,
    )
