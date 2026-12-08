"""Shared pytest fixtures for isolated backend database, cache, and auth."""

from __future__ import annotations

import pytest
from app.cache import DocumentCache, set_cache_for_tests
from app.crypto import reset_ephemeral_key_for_tests
from app.database import Database, set_db_for_tests


@pytest.fixture(autouse=True)
def isolated_backend_state(tmp_path, monkeypatch):
    """Give every test an isolated SQLite DB, in-memory cache, and clean env."""
    reset_ephemeral_key_for_tests()
    db_file = tmp_path / "test_mediscript.db"
    test_db = Database(f"sqlite:///{db_file}")
    test_db.init_schema()
    set_db_for_tests(test_db)

    test_cache = DocumentCache(redis_url="")
    set_cache_for_tests(test_cache)

    monkeypatch.setenv("ENV", "development")
    monkeypatch.setenv("RATE_LIMIT_LOGIN", "100/minute")
    monkeypatch.setenv("RATE_LIMIT_REGISTER", "100/minute")
    monkeypatch.setenv("RATE_LIMIT_UPLOAD", "100/minute")
    monkeypatch.setenv("RATE_LIMIT_CHAT", "100/minute")

    yield test_db

    test_db.close()
    set_db_for_tests(None)
    set_cache_for_tests(None)
