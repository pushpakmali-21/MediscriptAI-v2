"""Shared authentication helpers for MediScript-AI internal microservices."""

from __future__ import annotations

import hmac
import logging
import os
from pathlib import Path

from fastapi import Header, HTTPException, Request, status

logger = logging.getLogger(__name__)

MIN_TOKEN_BYTES = 32


def read_secret(env_var: str, file_env_var: str | None = None) -> str:
    """Read a secret from `<env_var>_FILE` (Docker secret) or `<env_var>`."""
    file_key = file_env_var or f"{env_var}_FILE"
    secret_file = os.environ.get(file_key, "").strip()
    if secret_file:
        path = Path(secret_file)
        if path.is_file():
            return path.read_text(encoding="utf-8").strip()
    return os.environ.get(env_var, "").strip()


def get_internal_api_token() -> str:
    """Return configured INTERNAL_API_TOKEN from env or Docker secret file."""
    return read_secret("INTERNAL_API_TOKEN")


def get_admin_api_token() -> str:
    """Return configured ADMIN_API_TOKEN from env or Docker secret file."""
    return read_secret("ADMIN_API_TOKEN")


def internal_auth_headers() -> dict[str, str]:
    """Build Authorization header for backend -> internal service calls."""
    token = get_internal_api_token()
    if not token:
        return {}
    return {"Authorization": f"Bearer {token}"}


def is_production_env() -> bool:
    return os.environ.get("ENV", "development").strip().lower() == "production"


def is_reset_allowed() -> bool:
    """`/reset` is enabled ONLY when ENV=development and ALLOW_RESET=true."""
    env_val = os.environ.get("ENV", "development").strip().lower()
    allow_val = os.environ.get("ALLOW_RESET", "false").strip().lower()
    return env_val == "development" and allow_val == "true"


def _extract_bearer_token(authorization: str | None) -> str:
    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    parts = authorization.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Authorization header format.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return parts[1].strip()


def _verify_service_token(provided: str, expected: str, token_name: str) -> None:
    if not expected:
        logger.error("%s is not configured; rejecting service call.", token_name)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"{token_name} is not configured.",
        )
    if is_production_env() and len(expected.encode("utf-8")) < MIN_TOKEN_BYTES:
        logger.error(
            "%s is shorter than %d bytes in production.", token_name, MIN_TOKEN_BYTES
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"{token_name} does not meet minimum length requirements.",
        )
    if not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid service authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def require_internal_auth(
    request: Request,
    authorization: str | None = Header(default=None),
) -> str:
    """FastAPI dependency protecting internal microservice endpoints."""
    provided = _extract_bearer_token(authorization)
    expected = get_internal_api_token()
    _verify_service_token(provided, expected, "INTERNAL_API_TOKEN")
    return "internal"


def require_admin_auth(
    request: Request,
    authorization: str | None = Header(default=None),
) -> str:
    """FastAPI dependency protecting admin-only RAG endpoints (/ingest, /reset)."""
    provided = _extract_bearer_token(authorization)
    expected = get_admin_api_token()
    _verify_service_token(provided, expected, "ADMIN_API_TOKEN")
    return "admin"


def require_reset_enabled(request: Request) -> None:
    """Allow /reset ONLY when ENV=development and ALLOW_RESET=true; otherwise 404."""
    client_host = request.client.host if request.client else "unknown"
    env_val = os.environ.get("ENV", "development").strip().lower()
    allow_val = os.environ.get("ALLOW_RESET", "false").strip().lower()
    if not is_reset_allowed():
        logger.warning(
            "Rejected /reset request from %s (ENV=%s, ALLOW_RESET=%s)",
            client_host,
            env_val,
            allow_val,
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Not Found",
        )
    logger.warning(
        "Permitted /reset precheck from %s (ENV=%s, ALLOW_RESET=%s)",
        client_host,
        env_val,
        allow_val,
    )
