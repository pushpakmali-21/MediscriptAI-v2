"""
Database layer for MediScript-AI (PostgreSQL primary, SQLite fallback for local/test).
Implements the D2 data minimization policy with encrypted sensitive columns.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from services.common.auth import is_production_env, read_secret

from .crypto import decrypt_json, decrypt_text, encrypt_json, encrypt_text

DEFAULT_SQLITE_PATH = Path(__file__).resolve().parents[1] / "data" / "mediscript.db"


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _to_iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat()


def _parse_dt(val: Any) -> datetime:
    if isinstance(val, datetime):
        return val.astimezone(UTC) if val.tzinfo else val.replace(tzinfo=UTC)
    parsed = datetime.fromisoformat(str(val))
    return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def get_database_url() -> str:
    url = read_secret("DATABASE_URL")
    if url:
        return url
    if is_production_env():
        raise RuntimeError(
            "DATABASE_URL must be configured to PostgreSQL when ENV=production."
        )
    return f"sqlite:///{DEFAULT_SQLITE_PATH}"


_POSTGRES_SCHEMA_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS users (
        id UUID PRIMARY KEY,
        email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        name TEXT NOT NULL DEFAULT '',
        role TEXT NOT NULL DEFAULT 'user',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS refresh_tokens (
        id UUID PRIMARY KEY,
        user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        token_hash TEXT UNIQUE NOT NULL,
        family_id UUID NOT NULL,
        expires_at TIMESTAMPTZ NOT NULL,
        revoked_at TIMESTAMPTZ NULL,
        replaced_by UUID NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_refresh_tokens_user_id ON refresh_tokens(user_id)",
    "CREATE INDEX IF NOT EXISTS idx_refresh_tokens_family_id ON refresh_tokens(family_id)",
    """
    CREATE TABLE IF NOT EXISTS user_profiles (
        user_id UUID PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
        encrypted_payload TEXT NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS documents (
        id UUID PRIMARY KEY,
        user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        document_type TEXT NOT NULL,
        extraction_method TEXT NOT NULL,
        page_count INTEGER NOT NULL DEFAULT 1,
        source_label TEXT NOT NULL DEFAULT '',
        encrypted_extracted_text TEXT NOT NULL,
        encrypted_explanation TEXT NOT NULL DEFAULT '',
        encrypted_medications_json TEXT NOT NULL DEFAULT '',
        encrypted_diagnoses_json TEXT NOT NULL DEFAULT '',
        encrypted_safety_alerts_json TEXT NOT NULL DEFAULT '',
        encrypted_glossary_terms_json TEXT NOT NULL DEFAULT '',
        encrypted_retrieved_sources_json TEXT NOT NULL DEFAULT '',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        expires_at TIMESTAMPTZ NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_documents_user_created ON documents(user_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_documents_expires_at ON documents(expires_at)",
    """
    CREATE TABLE IF NOT EXISTS chat_messages (
        id UUID PRIMARY KEY,
        user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        document_id UUID NULL REFERENCES documents(id) ON DELETE CASCADE,
        role TEXT NOT NULL,
        encrypted_content TEXT NOT NULL,
        safety_tier TEXT NOT NULL DEFAULT 'explanation',
        encrypted_sources_json TEXT NOT NULL DEFAULT '',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        expires_at TIMESTAMPTZ NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_chat_messages_user_doc ON chat_messages(user_id, document_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_chat_messages_expires_at ON chat_messages(expires_at)",
]

_SQLITE_SCHEMA_STATEMENTS = [
    stmt.replace("UUID", "TEXT")
    .replace("TIMESTAMPTZ", "TEXT")
    .replace("NOW()", "CURRENT_TIMESTAMP")
    for stmt in _POSTGRES_SCHEMA_STATEMENTS
]


class Database:
    """Unified repository supporting PostgreSQL (psycopg) and SQLite."""

    def __init__(self, database_url: str | None = None) -> None:
        self.database_url = database_url or get_database_url()
        self.is_postgres = self.database_url.startswith(
            ("postgresql://", "postgres://")
        )
        if is_production_env() and not self.is_postgres:
            raise RuntimeError(
                "SQLite is not permitted when ENV=production; configure PostgreSQL."
            )

        self._lock = threading.RLock()
        self._sqlite_conn: sqlite3.Connection | None = None
        if not self.is_postgres:
            raw_path = self.database_url.removeprefix("sqlite:///")
            if raw_path != ":memory:":
                Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
            self._sqlite_conn = sqlite3.connect(raw_path, check_same_thread=False)
            self._sqlite_conn.row_factory = sqlite3.Row
            self._sqlite_conn.execute("PRAGMA foreign_keys = ON")

    def close(self) -> None:
        if self._sqlite_conn is not None:
            self._sqlite_conn.close()
            self._sqlite_conn = None

    def _adapt_sql(self, sql: str) -> str:
        if self.is_postgres:
            return sql
        return sql.replace("%s", "?")

    @contextmanager
    def _cursor(self) -> Iterator[Any]:
        if self.is_postgres:
            import psycopg
            from psycopg.rows import dict_row

            with psycopg.connect(self.database_url, row_factory=dict_row) as conn:
                with conn.cursor() as cur:
                    yield cur
                conn.commit()
        else:
            assert self._sqlite_conn is not None
            with self._lock:
                cur = self._sqlite_conn.cursor()
                try:
                    yield cur
                    self._sqlite_conn.commit()
                except Exception:
                    self._sqlite_conn.rollback()
                    raise
                finally:
                    cur.close()

    @staticmethod
    def _row_to_dict(row: Any) -> dict[str, Any] | None:
        if row is None:
            return None
        if isinstance(row, dict):
            return {
                k: (str(v) if isinstance(v, uuid.UUID) else v) for k, v in row.items()
            }
        return dict(row)

    def init_schema(self) -> None:
        statements = (
            _POSTGRES_SCHEMA_STATEMENTS
            if self.is_postgres
            else _SQLITE_SCHEMA_STATEMENTS
        )
        with self._cursor() as cur:
            for stmt in statements:
                cur.execute(stmt)

    # ── Users ──────────────────────────────────────────────────────
    def create_user(
        self,
        email: str,
        password_hash: str,
        *,
        name: str = "",
        role: str = "user",
    ) -> dict[str, Any]:
        user_id = str(uuid.uuid4())
        normalized_email = email.strip().lower()
        now_dt = _utc_now()
        now_val = now_dt if self.is_postgres else _to_iso(now_dt)
        with self._cursor() as cur:
            cur.execute(
                self._adapt_sql(
                    """
                    INSERT INTO users (id, email, password_hash, name, role, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """
                ),
                (user_id, normalized_email, password_hash, name.strip(), role, now_val),
            )
        return {
            "id": user_id,
            "email": normalized_email,
            "name": name.strip(),
            "role": role,
            "created_at": _to_iso(now_dt),
        }

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        normalized_email = email.strip().lower()
        with self._cursor() as cur:
            cur.execute(
                self._adapt_sql(
                    "SELECT id, email, password_hash, name, role, created_at FROM users WHERE email = %s"
                ),
                (normalized_email,),
            )
            row = self._row_to_dict(cur.fetchone())
        if row and row.get("created_at") is not None:
            row["created_at"] = _to_iso(_parse_dt(row["created_at"]))
        return row

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        try:
            uuid.UUID(str(user_id))
        except ValueError:
            return None
        with self._cursor() as cur:
            cur.execute(
                self._adapt_sql(
                    "SELECT id, email, password_hash, name, role, created_at FROM users WHERE id = %s"
                ),
                (user_id,),
            )
            row = self._row_to_dict(cur.fetchone())
        if row and row.get("created_at") is not None:
            row["created_at"] = _to_iso(_parse_dt(row["created_at"]))
        return row

    def update_user_password(self, user_id: str, new_password_hash: str) -> bool:
        with self._cursor() as cur:
            cur.execute(
                self._adapt_sql("UPDATE users SET password_hash = %s WHERE id = %s"),
                (new_password_hash, user_id),
            )
            return cur.rowcount > 0

    def delete_user(self, user_id: str) -> bool:
        with self._cursor() as cur:
            cur.execute(
                self._adapt_sql("DELETE FROM chat_messages WHERE user_id = %s"),
                (user_id,),
            )
            cur.execute(
                self._adapt_sql("DELETE FROM documents WHERE user_id = %s"),
                (user_id,),
            )
            cur.execute(
                self._adapt_sql("DELETE FROM user_profiles WHERE user_id = %s"),
                (user_id,),
            )
            cur.execute(
                self._adapt_sql("DELETE FROM refresh_tokens WHERE user_id = %s"),
                (user_id,),
            )
            cur.execute(
                self._adapt_sql("DELETE FROM users WHERE id = %s"),
                (user_id,),
            )
            return cur.rowcount > 0

    # ── Refresh Tokens ─────────────────────────────────────────────
    def create_refresh_token(
        self,
        *,
        user_id: str,
        token_hash: str,
        family_id: str,
        expires_at: datetime,
        token_id: str | None = None,
    ) -> str:
        tid = token_id or str(uuid.uuid4())
        now_dt = _utc_now()
        exp_val = expires_at if self.is_postgres else _to_iso(expires_at)
        now_val = now_dt if self.is_postgres else _to_iso(now_dt)
        with self._cursor() as cur:
            cur.execute(
                self._adapt_sql(
                    """
                    INSERT INTO refresh_tokens (id, user_id, token_hash, family_id, expires_at, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """
                ),
                (tid, user_id, token_hash, family_id, exp_val, now_val),
            )
        return tid

    def get_refresh_token_by_hash(self, token_hash: str) -> dict[str, Any] | None:
        with self._cursor() as cur:
            cur.execute(
                self._adapt_sql(
                    """
                    SELECT id, user_id, token_hash, family_id, expires_at, revoked_at, replaced_by, created_at
                    FROM refresh_tokens WHERE token_hash = %s
                    """
                ),
                (token_hash,),
            )
            return self._row_to_dict(cur.fetchone())

    def rotate_refresh_token(
        self,
        *,
        old_token_id: str,
        user_id: str,
        family_id: str,
        new_token_hash: str,
        expires_at: datetime,
    ) -> str:
        new_id = str(uuid.uuid4())
        now_dt = _utc_now()
        now_val = now_dt if self.is_postgres else _to_iso(now_dt)
        exp_val = expires_at if self.is_postgres else _to_iso(expires_at)
        with self._cursor() as cur:
            cur.execute(
                self._adapt_sql(
                    """
                    UPDATE refresh_tokens
                    SET revoked_at = %s, replaced_by = %s
                    WHERE id = %s AND revoked_at IS NULL
                    """
                ),
                (now_val, new_id, old_token_id),
            )
            cur.execute(
                self._adapt_sql(
                    """
                    INSERT INTO refresh_tokens (id, user_id, token_hash, family_id, expires_at, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """
                ),
                (new_id, user_id, new_token_hash, family_id, exp_val, now_val),
            )
        return new_id

    def revoke_token_family(self, family_id: str) -> None:
        now_dt = _utc_now()
        now_val = now_dt if self.is_postgres else _to_iso(now_dt)
        with self._cursor() as cur:
            cur.execute(
                self._adapt_sql(
                    "UPDATE refresh_tokens SET revoked_at = %s WHERE family_id = %s AND revoked_at IS NULL"
                ),
                (now_val, family_id),
            )

    def revoke_refresh_token_by_hash(self, token_hash: str) -> None:
        now_dt = _utc_now()
        now_val = now_dt if self.is_postgres else _to_iso(now_dt)
        with self._cursor() as cur:
            cur.execute(
                self._adapt_sql(
                    "UPDATE refresh_tokens SET revoked_at = %s WHERE token_hash = %s AND revoked_at IS NULL"
                ),
                (now_val, token_hash),
            )

    def revoke_all_user_refresh_tokens(self, user_id: str) -> None:
        now_dt = _utc_now()
        now_val = now_dt if self.is_postgres else _to_iso(now_dt)
        with self._cursor() as cur:
            cur.execute(
                self._adapt_sql(
                    "UPDATE refresh_tokens SET revoked_at = %s WHERE user_id = %s AND revoked_at IS NULL"
                ),
                (now_val, user_id),
            )

    # ── Profiles (D2 encrypted payload) ────────────────────────────
    def get_profile(self, user_id: str) -> dict[str, Any]:
        with self._cursor() as cur:
            cur.execute(
                self._adapt_sql(
                    "SELECT encrypted_payload, updated_at FROM user_profiles WHERE user_id = %s"
                ),
                (user_id,),
            )
            row = self._row_to_dict(cur.fetchone())
        if not row:
            return {
                "name": "",
                "age": "",
                "weight": "",
                "allergies": [],
                "chronic_conditions": [],
                "current_medications": [],
                "pregnancy_flag": False,
                "lactation_flag": False,
                "updated_at": None,
            }
        payload = decrypt_json(row["encrypted_payload"], default={})
        if not isinstance(payload, dict):
            payload = {}
        payload.setdefault("name", "")
        payload.setdefault("age", "")
        payload.setdefault("weight", "")
        payload.setdefault("allergies", [])
        payload.setdefault("chronic_conditions", [])
        payload.setdefault("current_medications", [])
        payload.setdefault("pregnancy_flag", False)
        payload.setdefault("lactation_flag", False)
        payload["updated_at"] = (
            _to_iso(_parse_dt(row["updated_at"]))
            if row.get("updated_at") is not None
            else None
        )
        return payload

    def upsert_profile(
        self, user_id: str, profile_data: dict[str, Any]
    ) -> dict[str, Any]:
        stored_payload = {k: v for k, v in profile_data.items() if k != "updated_at"}
        encrypted = encrypt_json(stored_payload)
        now_dt = _utc_now()
        now_val = now_dt if self.is_postgres else _to_iso(now_dt)
        with self._cursor() as cur:
            cur.execute(
                self._adapt_sql("SELECT user_id FROM user_profiles WHERE user_id = %s"),
                (user_id,),
            )
            exists = cur.fetchone() is not None
            if exists:
                cur.execute(
                    self._adapt_sql(
                        "UPDATE user_profiles SET encrypted_payload = %s, updated_at = %s WHERE user_id = %s"
                    ),
                    (encrypted, now_val, user_id),
                )
            else:
                cur.execute(
                    self._adapt_sql(
                        "INSERT INTO user_profiles (user_id, encrypted_payload, updated_at) VALUES (%s, %s, %s)"
                    ),
                    (user_id, encrypted, now_val),
                )
        return {**stored_payload, "updated_at": _to_iso(now_dt)}

    # ── Documents (D2: extracted artifacts only, never raw files) ──
    def create_document(
        self,
        *,
        user_id: str,
        document_type: str,
        extraction_method: str,
        page_count: int,
        extracted_text: str,
        explanation: str = "",
        medications: list[dict[str, Any]] | None = None,
        diagnoses: list[str] | None = None,
        safety_alerts: list[dict[str, Any]] | None = None,
        glossary_terms: list[dict[str, Any]] | None = None,
        retrieved_sources: list[dict[str, Any]] | None = None,
        source_label: str = "",
        retention_days: int | None = None,
        doc_id: str | None = None,
        created_at: datetime | None = None,
        expires_at: datetime | None = None,
    ) -> dict[str, Any]:
        did = doc_id or str(uuid.uuid4())
        days = (
            retention_days
            if retention_days is not None
            else int(os.environ.get("RETENTION_DAYS", "30"))
        )
        now_dt = created_at or _utc_now()
        exp_dt = expires_at or (now_dt + timedelta(days=days))
        now_val = now_dt if self.is_postgres else _to_iso(now_dt)
        exp_val = exp_dt if self.is_postgres else _to_iso(exp_dt)

        with self._cursor() as cur:
            cur.execute(
                self._adapt_sql(
                    """
                    INSERT INTO documents (
                        id, user_id, document_type, extraction_method, page_count, source_label,
                        encrypted_extracted_text, encrypted_explanation, encrypted_medications_json,
                        encrypted_diagnoses_json, encrypted_safety_alerts_json,
                        encrypted_glossary_terms_json, encrypted_retrieved_sources_json,
                        created_at, expires_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """
                ),
                (
                    did,
                    user_id,
                    document_type,
                    extraction_method,
                    page_count,
                    source_label,
                    encrypt_text(extracted_text),
                    encrypt_text(explanation),
                    encrypt_json(medications or []),
                    encrypt_json(diagnoses or []),
                    encrypt_json(safety_alerts or []),
                    encrypt_json(glossary_terms or []),
                    encrypt_json(retrieved_sources or []),
                    now_val,
                    exp_val,
                ),
            )
        return {
            "id": did,
            "user_id": user_id,
            "document_type": document_type,
            "extraction_method": extraction_method,
            "page_count": page_count,
            "source_label": source_label,
            "created_at": _to_iso(now_dt),
            "expires_at": _to_iso(exp_dt),
        }

    def _hydrate_document(self, row: dict[str, Any]) -> dict[str, Any]:
        extracted_text = decrypt_text(row["encrypted_extracted_text"])
        return {
            "id": row["id"],
            "user_id": row["user_id"],
            "document_type": row["document_type"],
            "extraction_method": row["extraction_method"],
            "page_count": int(row["page_count"]),
            "source_label": row.get("source_label", ""),
            "text_preview": extracted_text[:350]
            + ("..." if len(extracted_text) > 350 else ""),
            "extracted_text": extracted_text,
            "explanation": decrypt_text(row["encrypted_explanation"]),
            "medications": decrypt_json(row["encrypted_medications_json"], default=[]),
            "diagnoses": decrypt_json(row["encrypted_diagnoses_json"], default=[]),
            "safety_alerts": decrypt_json(
                row["encrypted_safety_alerts_json"], default=[]
            ),
            "glossary_terms": decrypt_json(
                row["encrypted_glossary_terms_json"], default=[]
            ),
            "retrieved_sources": decrypt_json(
                row["encrypted_retrieved_sources_json"], default=[]
            ),
            "created_at": _to_iso(_parse_dt(row["created_at"])),
            "expires_at": _to_iso(_parse_dt(row["expires_at"])),
        }

    def list_documents(self, user_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self._cursor() as cur:
            cur.execute(
                self._adapt_sql(
                    """
                    SELECT id, user_id, document_type, extraction_method, page_count, source_label,
                           encrypted_extracted_text, encrypted_explanation, encrypted_medications_json,
                           encrypted_diagnoses_json, encrypted_safety_alerts_json,
                           encrypted_glossary_terms_json, encrypted_retrieved_sources_json,
                           created_at, expires_at
                    FROM documents
                    WHERE user_id = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """
                ),
                (user_id, limit),
            )
            rows = [self._row_to_dict(r) for r in cur.fetchall()]
        result = []
        for row in rows:
            if row is None:
                continue
            hydrated = self._hydrate_document(row)
            result.append(
                {
                    "id": hydrated["id"],
                    "document_type": hydrated["document_type"],
                    "extraction_method": hydrated["extraction_method"],
                    "page_count": hydrated["page_count"],
                    "text_preview": hydrated["text_preview"],
                    "medications_count": len(hydrated["medications"]),
                    "created_at": hydrated["created_at"],
                    "expires_at": hydrated["expires_at"],
                }
            )
        return result

    def get_document(self, doc_id: str, user_id: str) -> dict[str, Any] | None:
        try:
            uuid.UUID(str(doc_id))
        except ValueError:
            return None
        with self._cursor() as cur:
            cur.execute(
                self._adapt_sql(
                    """
                    SELECT id, user_id, document_type, extraction_method, page_count, source_label,
                           encrypted_extracted_text, encrypted_explanation, encrypted_medications_json,
                           encrypted_diagnoses_json, encrypted_safety_alerts_json,
                           encrypted_glossary_terms_json, encrypted_retrieved_sources_json,
                           created_at, expires_at
                    FROM documents
                    WHERE id = %s AND user_id = %s
                    """
                ),
                (doc_id, user_id),
            )
            row = self._row_to_dict(cur.fetchone())
        if not row:
            return None
        return self._hydrate_document(row)

    def update_document_medications(
        self,
        doc_id: str,
        user_id: str,
        medications: list[dict[str, Any]],
        safety_alerts: list[dict[str, Any]],
    ) -> bool:
        """Persist confirmed/verified medication items and recalculated safety alerts."""
        try:
            uuid.UUID(str(doc_id))
        except ValueError:
            return False
        with self._cursor() as cur:
            cur.execute(
                self._adapt_sql(
                    """
                    UPDATE documents
                    SET encrypted_medications_json = %s,
                        encrypted_safety_alerts_json = %s
                    WHERE id = %s AND user_id = %s
                    """
                ),
                (
                    encrypt_json(medications),
                    encrypt_json(safety_alerts),
                    doc_id,
                    user_id,
                ),
            )
            return cur.rowcount > 0

    def delete_document(self, doc_id: str, user_id: str) -> bool:
        try:
            uuid.UUID(str(doc_id))
        except ValueError:
            return False
        with self._cursor() as cur:
            cur.execute(
                self._adapt_sql(
                    "DELETE FROM chat_messages WHERE document_id = %s AND user_id = %s"
                ),
                (doc_id, user_id),
            )
            cur.execute(
                self._adapt_sql("DELETE FROM documents WHERE id = %s AND user_id = %s"),
                (doc_id, user_id),
            )
            return cur.rowcount > 0

    def list_user_document_ids(self, user_id: str) -> list[str]:
        with self._cursor() as cur:
            cur.execute(
                self._adapt_sql("SELECT id FROM documents WHERE user_id = %s"),
                (user_id,),
            )
            rows = [self._row_to_dict(r) for r in cur.fetchall()]
        return [str(r["id"]) for r in rows if r is not None]

    # ── Chat History ───────────────────────────────────────────────
    def create_chat_message(
        self,
        *,
        user_id: str,
        role: str,
        content: str,
        document_id: str | None = None,
        safety_tier: str = "explanation",
        retrieved_sources: list[dict[str, Any]] | None = None,
        retention_days: int | None = None,
        created_at: datetime | None = None,
        expires_at: datetime | None = None,
    ) -> dict[str, Any]:
        mid = str(uuid.uuid4())
        days = (
            retention_days
            if retention_days is not None
            else int(os.environ.get("RETENTION_DAYS", "30"))
        )
        now_dt = created_at or _utc_now()
        exp_dt = expires_at or (now_dt + timedelta(days=days))
        now_val = now_dt if self.is_postgres else _to_iso(now_dt)
        exp_val = exp_dt if self.is_postgres else _to_iso(exp_dt)
        valid_doc_id = None
        if document_id:
            try:
                uuid.UUID(str(document_id))
                valid_doc_id = document_id
            except ValueError:
                valid_doc_id = None

        with self._cursor() as cur:
            cur.execute(
                self._adapt_sql(
                    """
                    INSERT INTO chat_messages (
                        id, user_id, document_id, role, encrypted_content,
                        safety_tier, encrypted_sources_json, created_at, expires_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """
                ),
                (
                    mid,
                    user_id,
                    valid_doc_id,
                    role,
                    encrypt_text(content),
                    safety_tier,
                    encrypt_json(retrieved_sources or []),
                    now_val,
                    exp_val,
                ),
            )
        return {
            "id": mid,
            "user_id": user_id,
            "document_id": valid_doc_id,
            "role": role,
            "content": content,
            "safety_tier": safety_tier,
            "created_at": _to_iso(now_dt),
        }

    def list_chat_messages(
        self, user_id: str, document_id: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        with self._cursor() as cur:
            if document_id:
                cur.execute(
                    self._adapt_sql(
                        """
                        SELECT id, user_id, document_id, role, encrypted_content,
                               safety_tier, encrypted_sources_json, created_at, expires_at
                        FROM chat_messages
                        WHERE user_id = %s AND document_id = %s
                        ORDER BY created_at ASC
                        LIMIT %s
                        """
                    ),
                    (user_id, document_id, limit),
                )
            else:
                cur.execute(
                    self._adapt_sql(
                        """
                        SELECT id, user_id, document_id, role, encrypted_content,
                               safety_tier, encrypted_sources_json, created_at, expires_at
                        FROM chat_messages
                        WHERE user_id = %s
                        ORDER BY created_at ASC
                        LIMIT %s
                        """
                    ),
                    (user_id, limit),
                )
            rows = [self._row_to_dict(r) for r in cur.fetchall()]
        messages = []
        for row in rows:
            if row is None:
                continue
            messages.append(
                {
                    "id": row["id"],
                    "document_id": row["document_id"],
                    "role": row["role"],
                    "content": decrypt_text(row["encrypted_content"]),
                    "safety_tier": row["safety_tier"],
                    "retrieved_sources": decrypt_json(
                        row["encrypted_sources_json"], default=[]
                    ),
                    "created_at": _to_iso(_parse_dt(row["created_at"])),
                }
            )
        return messages

    # ── Retention Purge & Verification Helpers ─────────────────────
    def purge_expired(self, now: datetime | None = None) -> dict[str, Any]:
        cutoff = now or _utc_now()
        cutoff_val = cutoff if self.is_postgres else _to_iso(cutoff)
        with self._cursor() as cur:
            cur.execute(
                self._adapt_sql("SELECT id FROM documents WHERE expires_at <= %s"),
                (cutoff_val,),
            )
            expired_doc_ids = [
                str(r["id"])
                for r in (self._row_to_dict(x) for x in cur.fetchall())
                if r
            ]

            cur.execute(
                self._adapt_sql("DELETE FROM chat_messages WHERE expires_at <= %s"),
                (cutoff_val,),
            )
            deleted_chats = cur.rowcount

            if expired_doc_ids:
                for doc_id in expired_doc_ids:
                    cur.execute(
                        self._adapt_sql(
                            "DELETE FROM chat_messages WHERE document_id = %s"
                        ),
                        (doc_id,),
                    )
            cur.execute(
                self._adapt_sql("DELETE FROM documents WHERE expires_at <= %s"),
                (cutoff_val,),
            )
            deleted_docs = cur.rowcount

            cur.execute(
                self._adapt_sql(
                    "DELETE FROM refresh_tokens WHERE expires_at <= %s OR revoked_at IS NOT NULL AND revoked_at <= %s"
                ),
                (cutoff_val, cutoff_val),
            )
            deleted_tokens = cur.rowcount

        return {
            "expired_document_ids": expired_doc_ids,
            "deleted_documents": deleted_docs,
            "deleted_chat_messages": deleted_chats,
            "deleted_refresh_tokens": deleted_tokens,
        }

    def count_user_records(self, user_id: str) -> dict[str, int]:
        """Count all rows across all tables for a user (used in deletion tests)."""
        with self._cursor() as cur:
            cur.execute(
                self._adapt_sql("SELECT COUNT(*) AS c FROM users WHERE id = %s"),
                (user_id,),
            )
            users_c = int((self._row_to_dict(cur.fetchone()) or {}).get("c", 0))
            cur.execute(
                self._adapt_sql(
                    "SELECT COUNT(*) AS c FROM refresh_tokens WHERE user_id = %s"
                ),
                (user_id,),
            )
            tokens_c = int((self._row_to_dict(cur.fetchone()) or {}).get("c", 0))
            cur.execute(
                self._adapt_sql(
                    "SELECT COUNT(*) AS c FROM user_profiles WHERE user_id = %s"
                ),
                (user_id,),
            )
            profiles_c = int((self._row_to_dict(cur.fetchone()) or {}).get("c", 0))
            cur.execute(
                self._adapt_sql(
                    "SELECT COUNT(*) AS c FROM documents WHERE user_id = %s"
                ),
                (user_id,),
            )
            docs_c = int((self._row_to_dict(cur.fetchone()) or {}).get("c", 0))
            cur.execute(
                self._adapt_sql(
                    "SELECT COUNT(*) AS c FROM chat_messages WHERE user_id = %s"
                ),
                (user_id,),
            )
            chats_c = int((self._row_to_dict(cur.fetchone()) or {}).get("c", 0))
        return {
            "users": users_c,
            "refresh_tokens": tokens_c,
            "user_profiles": profiles_c,
            "documents": docs_c,
            "chat_messages": chats_c,
        }


_DB_INSTANCE: Database | None = None


def get_db() -> Database:
    global _DB_INSTANCE
    if _DB_INSTANCE is None:
        _DB_INSTANCE = Database()
        _DB_INSTANCE.init_schema()
    return _DB_INSTANCE


def set_db_for_tests(db: Database | None) -> None:
    global _DB_INSTANCE
    _DB_INSTANCE = db
