"""Application-level column encryption helpers for D2 patient data protection."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import secrets
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

from services.common.auth import is_production_env, read_secret

logger = logging.getLogger(__name__)

_ENC_PREFIX = "enc:v1:"
_EPHEMERAL_DEV_KEY: bytes | None = None


def _derive_fernet_key(raw_secret: str) -> bytes:
    """
    Accept either a valid 32-byte urlsafe-base64 Fernet key or derive one via SHA-256
    from an arbitrary secret passphrase.
    """
    candidate = raw_secret.strip().encode("utf-8")
    try:
        decoded = base64.urlsafe_b64decode(candidate)
        if len(decoded) == 32:
            # Verify Fernet accepts it directly
            Fernet(candidate)
            return candidate
    except (ValueError, TypeError):
        pass
    digest = hashlib.sha256(candidate).digest()
    return base64.urlsafe_b64encode(digest)


def _get_fernet() -> Fernet:
    global _EPHEMERAL_DEV_KEY
    raw = read_secret("DATA_ENCRYPTION_KEY")
    if not raw:
        if is_production_env():
            raise RuntimeError(
                "DATA_ENCRYPTION_KEY must be configured when ENV=production."
            )
        if _EPHEMERAL_DEV_KEY is None:
            logger.warning(
                "DATA_ENCRYPTION_KEY not set; using ephemeral development encryption key."
            )
            _EPHEMERAL_DEV_KEY = Fernet.generate_key()
        return Fernet(_EPHEMERAL_DEV_KEY)
    return Fernet(_derive_fernet_key(raw))


def validate_encryption_config() -> None:
    """Ensure production deployments have an explicit DATA_ENCRYPTION_KEY."""
    if is_production_env() and not read_secret("DATA_ENCRYPTION_KEY"):
        raise RuntimeError("DATA_ENCRYPTION_KEY must be set when ENV=production.")


def reset_ephemeral_key_for_tests() -> None:
    """Reset in-memory ephemeral key (intended only for test isolation)."""
    global _EPHEMERAL_DEV_KEY
    _EPHEMERAL_DEV_KEY = None


def generate_encryption_key() -> str:
    """Generate a fresh Fernet key suitable for DATA_ENCRYPTION_KEY."""
    return base64.urlsafe_b64encode(secrets.token_bytes(32)).decode("ascii")


def encrypt_text(plaintext: str) -> str:
    """Encrypt text with authenticated encryption (Fernet AES-128-CBC + HMAC-SHA256)."""
    if plaintext == "":
        return ""
    token = _get_fernet().encrypt(plaintext.encode("utf-8")).decode("ascii")
    return f"{_ENC_PREFIX}{token}"


def decrypt_text(ciphertext: str) -> str:
    """Decrypt text previously encrypted by `encrypt_text`."""
    if ciphertext == "":
        return ""
    if not ciphertext.startswith(_ENC_PREFIX):
        return ciphertext
    token = ciphertext[len(_ENC_PREFIX) :].encode("ascii")
    try:
        return _get_fernet().decrypt(token).decode("utf-8")
    except InvalidToken as exc:
        raise ValueError("Unable to decrypt stored field with configured key.") from exc


def encrypt_json(value: Any) -> str:
    return encrypt_text(json.dumps(value, ensure_ascii=False))


def decrypt_json(ciphertext: str, default: Any = None) -> Any:
    if not ciphertext:
        return default
    raw = decrypt_text(ciphertext)
    if not raw:
        return default
    return json.loads(raw)
