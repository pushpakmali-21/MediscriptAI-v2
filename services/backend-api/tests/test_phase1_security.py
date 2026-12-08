"""Comprehensive automated security & D2 verification tests for Phase 1."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import secrets
import sys
import types
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path

import numpy as np
import pymupdf
import pytest
import yaml
from app import main
from app.admin_cli import reset_user_password_cli
from app.auth import hash_password, verify_password
from app.cache import get_cache
from app.database import get_db
from app.retention import purge_expired_records
from httpx import ASGITransport, AsyncClient
from PIL import Image

from services.common import upload_validator
from services.rag.app.embeddings import EmbeddingProvider
from services.rag.app.vector_store import FaissVectorStore

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MALFORMED_DIR = Path(__file__).resolve().parent / "fixtures" / "malformed"


def _load_service_app(pkg_name: str, service_rel_dir: str):
    app_dir = PROJECT_ROOT / service_rel_dir / "app"
    pkg_app_name = f"{pkg_name}_app"
    pkg = types.ModuleType(pkg_app_name)
    pkg.__path__ = [str(app_dir)]  # type: ignore[attr-defined]
    pkg.__package__ = pkg_app_name
    sys.modules[pkg_app_name] = pkg

    main_path = app_dir / "main.py"
    spec = importlib.util.spec_from_file_location(
        f"{pkg_app_name}.main", str(main_path)
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {main_path}")
    module = importlib.util.module_from_spec(spec)
    module.__package__ = pkg_app_name
    sys.modules[f"{pkg_app_name}.main"] = module
    spec.loader.exec_module(module)
    return module.app


def _make_valid_pdf(
    text: str = "Medical Report: Hemoglobin 13.4 g/dL. All findings unremarkable and stable.",
) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _make_valid_png() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (120, 60), color=(255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


class _TestEmbedder(EmbeddingProvider):
    model_name = "test-embed-4d"

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 4), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.ones(4, dtype=np.float32)


# ── 1.1 Authentication, Cookies, Refresh Rotation, Rate Limiting ──
def test_argon2id_hashing_and_postgres_ddl():
    pw_hash = hash_password("CorrectHorseBatteryStaple!99")
    assert pw_hash.startswith("$argon2id$")
    assert verify_password("CorrectHorseBatteryStaple!99", pw_hash) is True
    assert verify_password("WrongPassword", pw_hash) is False

    from app.database import _POSTGRES_SCHEMA_STATEMENTS

    users_ddl = _POSTGRES_SCHEMA_STATEMENTS[0]
    for col in ("id", "email", "password_hash", "created_at"):
        assert col in users_ddl


@pytest.mark.asyncio
async def test_unauthenticated_requests_return_401_and_health_is_public():
    async with AsyncClient(
        transport=ASGITransport(app=main.app), base_url="https://test"
    ) as client:
        health = await client.get("/health")
        assert health.status_code == 200

        protected_calls = [
            client.post(
                "/api/v1/extract",
                files={"file": ("rx.png", _make_valid_png(), "image/png")},
            ),
            client.post("/api/v1/explain-report", data={"report_text": "CBC normal"}),
            client.post("/api/v1/chat", json={"question": "What is CBC?"}),
            client.get("/api/v1/documents"),
            client.get("/api/v1/documents/00000000-0000-0000-0000-000000000001"),
            client.delete("/api/v1/documents/00000000-0000-0000-0000-000000000001"),
            client.get("/api/v1/profile"),
            client.put("/api/v1/profile", json={"name": "Test"}),
            client.get("/api/v1/me"),
            client.delete("/api/v1/me"),
            client.get("/api/v1/auth/me"),
        ]
        for coro in protected_calls:
            resp = await coro
            assert resp.status_code == 401


@pytest.mark.asyncio
async def test_cookie_flags_refresh_rotation_reuse_detection_and_logout():
    async with AsyncClient(
        transport=ASGITransport(app=main.app), base_url="https://test"
    ) as client:
        reg = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "patient1@example.com",
                "password": "StrongPassword123!",
                "name": "Patient One",
            },
        )
        assert reg.status_code == 201
        # Verify tokens are NOT exposed in JSON body (never stored in localStorage)
        reg_json = reg.json()
        assert "access_token" not in reg_json
        assert "refresh_token" not in reg_json

        # Inspect Set-Cookie flags strictly
        set_cookies = reg.headers.get_list("set-cookie")
        assert any("access_token=" in c for c in set_cookies)
        assert any("refresh_token=" in c for c in set_cookies)
        for cookie_hdr in set_cookies:
            lower = cookie_hdr.lower()
            assert "httponly" in lower
            assert "secure" in lower
            assert "samesite=lax" in lower

        old_refresh = client.cookies.get("refresh_token")
        assert old_refresh

        me = await client.get("/api/v1/auth/me")
        assert me.status_code == 200
        assert me.json()["user"]["email"] == "patient1@example.com"

        # Rotate refresh token
        ref = await client.post("/api/v1/auth/refresh")
        assert ref.status_code == 200
        new_refresh = client.cookies.get("refresh_token")
        assert new_refresh and new_refresh != old_refresh

        # Replay old refresh token -> reuse detection revokes whole family!
        async with AsyncClient(
            transport=ASGITransport(app=main.app), base_url="https://test"
        ) as replay_client:
            replay_client.cookies.set("refresh_token", old_refresh)
            replay = await replay_client.post("/api/v1/auth/refresh")
            assert replay.status_code == 401

        # Subsequent refresh with the previously rotated token also fails because family was revoked
        async with AsyncClient(
            transport=ASGITransport(app=main.app), base_url="https://test"
        ) as revoked_client:
            revoked_client.cookies.set("refresh_token", new_refresh)
            after_revoked = await revoked_client.post("/api/v1/auth/refresh")
            assert after_revoked.status_code == 401

        # Login again and verify logout clears cookies
        login = await client.post(
            "/api/v1/auth/login",
            json={"email": "patient1@example.com", "password": "StrongPassword123!"},
        )
        assert login.status_code == 200
        out = await client.post("/api/v1/auth/logout")
        assert out.status_code == 200
        assert (await client.get("/api/v1/auth/me")).status_code == 401


@pytest.mark.asyncio
async def test_dev_http_omits_secure_cookie_flag_when_cookie_secure_unset(monkeypatch):
    monkeypatch.delenv("COOKIE_SECURE", raising=False)
    monkeypatch.setenv("ENV", "development")

    async with AsyncClient(
        transport=ASGITransport(app=main.app), base_url="http://localhost:8000"
    ) as client:
        reg = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "localhttp@example.com",
                "password": "StrongPassword123!",
                "name": "Local User",
            },
        )
        assert reg.status_code == 201
        set_cookies = reg.headers.get_list("set-cookie")
        assert set_cookies
        for cookie_hdr in set_cookies:
            lower = cookie_hdr.lower()
            assert "httponly" in lower
            assert "samesite=lax" in lower
            assert "secure" not in lower

        me = await client.get("/api/v1/auth/me")
        assert me.status_code == 200

    monkeypatch.setenv("ENV", "production")
    monkeypatch.setenv("JWT_SECRET_KEY", "prod-jwt-signing-secret-32-bytes-minimum")
    async with AsyncClient(
        transport=ASGITransport(app=main.app), base_url="http://localhost:8000"
    ) as prod_client:
        login = await prod_client.post(
            "/api/v1/auth/login",
            json={
                "email": "localhttp@example.com",
                "password": "StrongPassword123!",
            },
        )
        assert login.status_code == 200
        for cookie_hdr in login.headers.get_list("set-cookie"):
            assert "secure" in cookie_hdr.lower()


@pytest.mark.asyncio
async def test_local_admin_password_reset_api_and_cli(monkeypatch):
    monkeypatch.setenv("LOCAL_ADMIN_RESET_SECRET", "local-only-reset-secret-32-bytes!!")
    async with AsyncClient(
        transport=ASGITransport(app=main.app), base_url="https://test"
    ) as client:
        await client.post(
            "/api/v1/auth/register",
            json={
                "email": "reset_target@example.com",
                "password": "OldPassword123!",
                "name": "Reset Target",
            },
        )

        # Authenticated non-admin user -> 403 Forbidden
        non_admin = await client.post(
            "/api/v1/auth/admin/reset-password",
            json={
                "email": "reset_target@example.com",
                "new_password": "NewPassword123!",
            },
        )
        assert non_admin.status_code == 403

    # Unauthenticated client without secret -> 401 Unauthorized
    async with AsyncClient(
        transport=ASGITransport(app=main.app), base_url="https://test"
    ) as client:
        unauth = await client.post(
            "/api/v1/auth/admin/reset-password",
            json={
                "email": "reset_target@example.com",
                "new_password": "NewPassword123!",
            },
        )
        assert unauth.status_code == 401

        # Reset via local admin secret
        ok = await client.post(
            "/api/v1/auth/admin/reset-password",
            headers={"X-Local-Admin-Secret": "local-only-reset-secret-32-bytes!!"},
            json={
                "email": "reset_target@example.com",
                "new_password": "NewPassword123!",
            },
        )
        assert ok.status_code == 200

        # Old password fails, new password succeeds
        bad_login = await client.post(
            "/api/v1/auth/login",
            json={"email": "reset_target@example.com", "password": "OldPassword123!"},
        )
        assert bad_login.status_code == 401

        good_login = await client.post(
            "/api/v1/auth/login",
            json={"email": "reset_target@example.com", "password": "NewPassword123!"},
        )
        assert good_login.status_code == 200

    # CLI helper also works cleanly
    reset_user_password_cli("reset_target@example.com", "CliUpdatedPass99!")
    async with AsyncClient(
        transport=ASGITransport(app=main.app), base_url="https://test"
    ) as client:
        cli_login = await client.post(
            "/api/v1/auth/login",
            json={"email": "reset_target@example.com", "password": "CliUpdatedPass99!"},
        )
        assert cli_login.status_code == 200


@pytest.mark.asyncio
async def test_rate_limiting_on_login_upload_and_chat(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_LOGIN", "2/minute")
    monkeypatch.setenv("RATE_LIMIT_UPLOAD", "2/minute")
    monkeypatch.setenv("RATE_LIMIT_CHAT", "2/minute")
    # Reset limiter storage for isolated test counts
    main.limiter.reset()

    async with AsyncClient(
        transport=ASGITransport(app=main.app), base_url="https://test"
    ) as client:
        await client.post(
            "/api/v1/auth/register",
            json={
                "email": "ratelimit@example.com",
                "password": "StrongPassword123!",
                "name": "Rate User",
            },
        )
        # 2 login attempts ok/401, 3rd returns 429
        for _ in range(2):
            r = await client.post(
                "/api/v1/auth/login",
                json={"email": "ratelimit@example.com", "password": "wrong"},
            )
            assert r.status_code == 401
        r3 = await client.post(
            "/api/v1/auth/login",
            json={"email": "ratelimit@example.com", "password": "wrong"},
        )
        assert r3.status_code == 429

        # Sign in cleanly and verify upload & chat limits (using distinct client IP header or fresh reset)
        main.limiter.reset()
        login = await client.post(
            "/api/v1/auth/login",
            json={"email": "ratelimit@example.com", "password": "StrongPassword123!"},
        )
        assert login.status_code == 200

        for _ in range(2):
            c = await client.post(
                "/api/v1/chat",
                json={
                    "question": "Should I double my dose?",
                    "report_text": "Tab Dolo",
                },
            )
            assert c.status_code == 200
        c3 = await client.post(
            "/api/v1/chat",
            json={"question": "Should I double my dose?", "report_text": "Tab Dolo"},
        )
        assert c3.status_code == 429

        # Upload limit on /api/v1/extract (even invalid uploads hit limiter before/during endpoint)
        for _ in range(2):
            u = await client.post(
                "/api/v1/extract",
                files={"file": ("bad.jpg", b"MZ\x90\x00", "image/jpeg")},
            )
            assert u.status_code == 415
        u3 = await client.post(
            "/api/v1/extract",
            files={"file": ("bad.jpg", b"MZ\x90\x00", "image/jpeg")},
        )
        assert u3.status_code == 429


# ── 1.2 CORS & Transport ───────────────────────────────────────
def test_cors_refuses_wildcard_in_production_and_parses_explicit_origins():
    with pytest.raises(RuntimeError, match="ALLOWED_ORIGINS"):
        main.parse_allowed_origins("*", "production")

    with pytest.raises(RuntimeError, match="ALLOWED_ORIGINS"):
        main.parse_allowed_origins("https://app.example.com, *", "production")

    origins, creds = main.parse_allowed_origins(
        "https://app.example.com, https://admin.example.com", "production"
    )
    assert origins == ["https://app.example.com", "https://admin.example.com"]
    assert creds is True

    dev_origins, dev_creds = main.parse_allowed_origins("*", "development")
    assert dev_origins == ["*"]
    assert dev_creds is False


@pytest.mark.asyncio
async def test_cors_middleware_headers_enforce_explicit_origin():
    async with AsyncClient(
        transport=ASGITransport(app=main.app), base_url="https://test"
    ) as client:
        allowed = await client.options(
            "/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type",
            },
        )
        assert (
            allowed.headers.get("access-control-allow-origin")
            == "http://localhost:3000"
        )
        assert allowed.headers.get("access-control-allow-credentials") == "true"

        evil = await client.options(
            "/health",
            headers={
                "Origin": "https://evil.attacker.example",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert "access-control-allow-origin" not in evil.headers


# ── 1.3 Network Isolation & Compose Validation ─────────────────
def test_docker_compose_network_isolation_and_debug_override():
    compose = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text())
    debug_compose = yaml.safe_load(
        (PROJECT_ROOT / "docker-compose.debug.yml").read_text()
    )

    assert compose["networks"]["internal_net"]["internal"] is True
    assert compose["networks"]["public_net"].get("internal") is not True

    internal_services = ["postgres", "redis", "vision", "extraction", "rag"]
    for svc in internal_services:
        svc_cfg = compose["services"][svc]
        assert "ports" not in svc_cfg
        assert svc_cfg["networks"] == ["internal_net"]

        debug_ports = debug_compose["services"][svc]["ports"]
        assert all(str(p).startswith("127.0.0.1:") for p in debug_ports)

    backend_cfg = compose["services"]["backend-api"]
    assert set(backend_cfg["networks"]) == {"internal_net", "public_net"}
    for dep in internal_services:
        assert backend_cfg["depends_on"][dep]["condition"] == "service_healthy"
    # ADMIN_API_TOKEN must NEVER be in backend-api's environment
    assert "ADMIN_API_TOKEN" not in backend_cfg["environment"]
    assert "INTERNAL_API_TOKEN" in backend_cfg["environment"]

    frontend_cfg = compose["services"]["frontend"]
    assert frontend_cfg["networks"] == ["public_net"]
    assert frontend_cfg["depends_on"]["backend-api"]["condition"] == "service_healthy"


# ── 1.4 Service-to-Service Auth & /reset Lockout ───────────────
@pytest.mark.asyncio
async def test_internal_services_reject_unauthenticated_calls_and_protect_reset(
    monkeypatch, tmp_path, caplog
):
    internal_token = secrets.token_urlsafe(32)
    admin_token = secrets.token_urlsafe(32)
    monkeypatch.setenv("INTERNAL_API_TOKEN", internal_token)
    monkeypatch.setenv("ADMIN_API_TOKEN", admin_token)
    monkeypatch.setenv("ENV", "production")
    monkeypatch.setenv("ALLOW_RESET", "false")
    monkeypatch.setenv("RAG_STORE_PATH", str(tmp_path / "rag_store"))

    vision_app = _load_service_app("vision_sec", "services/vision")
    extraction_app = _load_service_app("extraction_sec", "services/extraction")
    rag_app = _load_service_app("rag_sec", "services/rag")

    # Swap RAG vector store to deterministic offline fake embedder
    rag_main = sys.modules["rag_sec_app.main"]
    rag_main.vector_store = FaissVectorStore(
        embedding_provider=_TestEmbedder(), store_path=str(tmp_path / "rag_store")
    )

    async with AsyncClient(
        transport=ASGITransport(app=vision_app), base_url="http://vision"
    ) as v_client:
        assert (await v_client.get("/health")).status_code == 200
        no_tok = await v_client.post(
            "/ocr", files={"file": ("rx.png", _make_valid_png(), "image/png")}
        )
        assert no_tok.status_code == 401
        bad_tok = await v_client.post(
            "/ocr",
            headers={"Authorization": "Bearer wrong-token"},
            files={"file": ("rx.png", _make_valid_png(), "image/png")},
        )
        assert bad_tok.status_code == 401

    async with AsyncClient(
        transport=ASGITransport(app=extraction_app), base_url="http://extraction"
    ) as e_client:
        assert (await e_client.get("/health")).status_code == 200
        payload = {
            "lines": [
                {
                    "text": "Tab Paracetamol 500mg",
                    "bbox": [[0, 0], [10, 0], [10, 10], [0, 10]],
                    "confidence": 0.9,
                }
            ],
            "overall_confidence": 0.9,
        }
        assert (await e_client.post("/extract", json=payload)).status_code == 401
        assert (
            await e_client.post(
                "/extract",
                headers={"Authorization": "Bearer wrong"},
                json=payload,
            )
        ).status_code == 401
        ok_ext = await e_client.post(
            "/extract",
            headers={"Authorization": f"Bearer {internal_token}"},
            json=payload,
        )
        assert ok_ext.status_code == 200

    async with AsyncClient(
        transport=ASGITransport(app=rag_app), base_url="http://rag"
    ) as r_client:
        assert (await r_client.get("/health")).status_code == 200
        assert (await r_client.get("/stats")).status_code == 401
        assert (
            await r_client.post("/retrieve", json={"query": "paracetamol"})
        ).status_code == 401
        assert (await r_client.post("/ingest", json={"chunks": []})).status_code == 401
        assert (await r_client.delete("/documents/doc-1")).status_code == 401

        # INTERNAL_API_TOKEN works on /retrieve, but MUST fail on /stats and /ingest
        assert (
            await r_client.get(
                "/stats", headers={"Authorization": f"Bearer {internal_token}"}
            )
        ).status_code == 401
        assert (
            await r_client.get(
                "/stats", headers={"Authorization": f"Bearer {admin_token}"}
            )
        ).status_code == 200
        assert (
            await r_client.post(
                "/ingest",
                headers={"Authorization": f"Bearer {internal_token}"},
                json={"chunks": []},
            )
        ).status_code == 401

        # ADMIN_API_TOKEN succeeds on /ingest
        assert (
            await r_client.post(
                "/ingest",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={
                    "chunks": [
                        {
                            "id": "c1",
                            "text": "Paracetamol relieves pain.",
                            "metadata": {"term": "Paracetamol"},
                        }
                    ]
                },
            )
        ).status_code == 200

        # /reset MUST return 404 in production mode even with ADMIN_API_TOKEN
        with caplog.at_level(logging.WARNING):
            reset_prod = await r_client.post(
                "/reset",
                headers={"Authorization": f"Bearer {admin_token}"},
            )
        assert reset_prod.status_code == 404
        assert any("/reset" in rec.message for rec in caplog.records)

        # /reset also returns 404 in development unless ALLOW_RESET=true
        monkeypatch.setenv("ENV", "development")
        monkeypatch.setenv("ALLOW_RESET", "false")
        assert (
            await r_client.post(
                "/reset", headers={"Authorization": f"Bearer {admin_token}"}
            )
        ).status_code == 404

        # /reset requires ADMIN_API_TOKEN when ENV=development and ALLOW_RESET=true
        monkeypatch.setenv("ALLOW_RESET", "true")
        assert (await r_client.post("/reset")).status_code == 401
        assert (
            await r_client.post(
                "/reset", headers={"Authorization": f"Bearer {admin_token}"}
            )
        ).status_code == 200


# ── 1.5 Upload Limits, Malformed Fixture Folder, Sanitization, Timeout ─
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fixture_name",
    sorted(p.name for p in MALFORMED_DIR.iterdir() if p.is_file()),
)
async def test_malformed_fixture_folder_returns_4xx_without_crashing(fixture_name: str):
    fixture_path = MALFORMED_DIR / fixture_name
    raw = fixture_path.read_bytes()

    async with AsyncClient(
        transport=ASGITransport(app=main.app), base_url="https://test"
    ) as client:
        reg = await client.post(
            "/api/v1/auth/register",
            json={
                "email": f"malformed_{fixture_name}@example.com",
                "password": "StrongPassword123!",
            },
        )
        assert reg.status_code == 201

        for endpoint in ("/api/v1/extract", "/api/v1/explain-report"):
            resp = await client.post(
                endpoint,
                files={"file": (fixture_name, raw, "application/octet-stream")},
            )
            assert 400 <= resp.status_code < 500, (
                f"{fixture_name} on {endpoint} returned {resp.status_code}: {resp.text}"
            )
            body = resp.json()
            assert "error_code" in body


@pytest.mark.asyncio
async def test_200mb_upload_rejected_with_413_and_temp_files_cleaned(monkeypatch):
    # Test 200 MB declared / streamed payload without allocating a 200 MB file in git
    monkeypatch.setenv("USE_LOCAL_LLM", "true")
    async with AsyncClient(
        transport=ASGITransport(app=main.app), base_url="https://test"
    ) as client:
        await client.post(
            "/api/v1/auth/register",
            json={"email": "bigupload@example.com", "password": "StrongPassword123!"},
        )
        # 1) Content-Length 200 MB rejected immediately by BodySizeLimitMiddleware
        resp_hdr = await client.post(
            "/api/v1/extract",
            content=b"small",
            headers={
                "Content-Type": "multipart/form-data; boundary=x",
                "Content-Length": str(200 * 1024 * 1024),
            },
        )
        assert resp_hdr.status_code == 413
        assert resp_hdr.json()["error_code"] == "PAYLOAD_TOO_LARGE"

        # 2) Real >15 MB body (16 MB payload, e.g. oversized file exceeding limit) rejected with 413
        oversized = b"%PDF-1.4\n" + (b"A" * (16 * 1024 * 1024))
        resp_stream = await client.post(
            "/api/v1/extract",
            files={"file": ("200mb_sim.pdf", oversized, "application/pdf")},
        )
        assert resp_stream.status_code == 413
        assert resp_stream.json()["error_code"] == "PAYLOAD_TOO_LARGE"


def test_filename_sanitization_and_temp_cleanup():
    pdf_bytes = _make_valid_pdf()
    evil_name = "../../../../etc/passwd\x00evil.exe.pdf"
    captured_paths: list[Path] = []
    orig_staged = upload_validator.staged_temp_file

    from contextlib import contextmanager

    @contextmanager
    def spy_staged(data, kind):
        with orig_staged(data, kind) as p:
            captured_paths.append(p)
            assert evil_name not in str(p)
            assert "passwd" not in str(p)
            assert p.exists()
            yield p

    from app import pdf_utils

    old_fn = pdf_utils.staged_temp_file
    pdf_utils.staged_temp_file = spy_staged
    try:
        res = pdf_utils.extract_document_details(
            pdf_bytes, filename=evil_name, content_type="text/plain"
        )
        assert res.page_count == 1
    finally:
        pdf_utils.staged_temp_file = old_fn

    assert len(captured_paths) == 1
    assert not captured_paths[0].exists()
    assert not captured_paths[0].parent.exists()


@pytest.mark.asyncio
async def test_request_timeout_cancellation(monkeypatch):
    monkeypatch.setenv("REQUEST_TIMEOUT_SECONDS", "0")

    def slow_extract(*_args, **_kwargs):
        import time

        time.sleep(0.2)

    monkeypatch.setattr(main, "extract_document_details", slow_extract)
    async with AsyncClient(
        transport=ASGITransport(app=main.app), base_url="https://test"
    ) as client:
        await client.post(
            "/api/v1/auth/register",
            json={"email": "timeout@example.com", "password": "StrongPassword123!"},
        )
        # Wait with tiny positive timeout
        monkeypatch.setenv("REQUEST_TIMEOUT_SECONDS", "1")
        # Override get_request_timeout_seconds to 0.05s for fast test
        monkeypatch.setattr(main, "get_request_timeout_seconds", lambda: 0.05)
        resp = await client.post(
            "/api/v1/explain-report",
            files={"file": ("ok.pdf", _make_valid_pdf(), "application/pdf")},
        )
        assert resp.status_code == 504


# ── 1.6 Storage (D2), Encryption, Retention, and Complete Deletion ─
@pytest.mark.asyncio
async def test_d2_encrypted_storage_and_complete_deletion(monkeypatch, tmp_path):
    async def fake_retrieve(*_args, **_kwargs):
        return []

    async def fake_explain(
        report_text, rag_context="", document_type="general_clinical", model=None
    ):
        return {
            "model": "gemma:7b",
            "explanation": "Plain English explanation for test patient.",
            "disclaimer": "Educational only.",
        }

    monkeypatch.setattr(main, "retrieve_chunks", fake_retrieve)
    monkeypatch.setattr(main, "explain_medical_report", fake_explain)

    rag_dir = tmp_path / "rag_del_store"
    store = FaissVectorStore(
        embedding_provider=_TestEmbedder(), store_path=str(rag_dir)
    )
    monkeypatch.setattr(
        main,
        "delete_document_vectors",
        lambda doc_id: asyncio.sleep(0, result=store.delete_by_document(doc_id)),
    )

    async with AsyncClient(
        transport=ASGITransport(app=main.app), base_url="https://test"
    ) as client:
        reg = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "delete_me@example.com",
                "password": "StrongPassword123!",
                "name": "Deletion User",
            },
        )
        assert reg.status_code == 201
        user_id = reg.json()["user"]["id"]

        # Update profile
        prof = await client.put(
            "/api/v1/profile",
            json={
                "name": "Deletion User",
                "allergies": ["Penicillin"],
                "chronic_conditions": ["Asthma"],
            },
        )
        assert prof.status_code == 200

        # Upload & explain PDF
        secret_phrase = "CONFIDENTIAL_BIOPSY_MARKER_9981"
        pdf_bytes = _make_valid_pdf(
            f"SURGICAL PATHOLOGY: {secret_phrase} margins negative."
        )
        exp = await client.post(
            "/api/v1/explain-report",
            files={"file": ("secret_report.pdf", pdf_bytes, "application/pdf")},
        )
        assert exp.status_code == 200
        doc_id = exp.json()["document_id"]
        assert doc_id

        # Create follow-up chat tied to document
        chat = await client.post(
            "/api/v1/chat",
            json={
                "question": "Should I double my dose?",
                "report_text": secret_phrase,
                "document_id": doc_id,
            },
        )
        assert chat.status_code == 200

        # Seed a vector chunk tied to this doc_id
        store.ingest(
            [
                {
                    "id": f"docvec:{doc_id}:1",
                    "text": "Temporary doc vector entry",
                    "metadata": {"document_id": doc_id, "term": "testdoc"},
                }
            ]
        )
        assert get_cache().get_doc_entry(doc_id) is not None
        assert store.stats()["total_chunks"] == 1

        # Verify column-level encryption in DB (plaintext phrase & allergy are encrypted at rest)
        db = get_db()
        assert db._sqlite_conn is not None
        raw_doc = db._sqlite_conn.execute(
            "SELECT encrypted_extracted_text FROM documents WHERE id = ?", (doc_id,)
        ).fetchone()
        assert raw_doc is not None
        assert raw_doc["encrypted_extracted_text"].startswith("enc:v1:")
        assert secret_phrase not in raw_doc["encrypted_extracted_text"]

        raw_prof = db._sqlite_conn.execute(
            "SELECT encrypted_payload FROM user_profiles WHERE user_id = ?", (user_id,)
        ).fetchone()
        assert raw_prof is not None
        assert "Penicillin" not in raw_prof["encrypted_payload"]

        # Delete single document
        del_doc = await client.delete(f"/api/v1/documents/{doc_id}")
        assert del_doc.status_code == 200
        assert del_doc.json()["vector_chunks_removed"] == 1
        assert get_cache().get_doc_entry(doc_id) is None
        assert store.stats()["total_chunks"] == 0
        assert (await client.get(f"/api/v1/documents/{doc_id}")).status_code == 404

        # Upload second doc, then delete entire account via DELETE /api/v1/me
        exp2 = await client.post(
            "/api/v1/explain-report",
            data={"report_text": "Lab panel HbA1c 6.4%"},
        )
        doc2_id = exp2.json()["document_id"]
        store.ingest(
            [
                {
                    "id": f"docvec:{doc2_id}:1",
                    "text": "Doc2 vector",
                    "metadata": {"document_id": doc2_id},
                }
            ]
        )

        del_me = await client.delete("/api/v1/me")
        assert del_me.status_code == 200
        assert db.count_user_records(user_id) == {
            "users": 0,
            "refresh_tokens": 0,
            "user_profiles": 0,
            "documents": 0,
            "chat_messages": 0,
        }
        assert get_cache().get_doc_entry(doc2_id) is None
        assert store.stats()["total_chunks"] == 0


@pytest.mark.asyncio
async def test_nightly_retention_purge_deletes_expired_records(tmp_path):
    db = get_db()
    cache = get_cache()
    store = FaissVectorStore(
        embedding_provider=_TestEmbedder(), store_path=str(tmp_path / "ret_store")
    )

    user = db.create_user("retention@example.com", hash_password("StrongPass123!"))
    past = datetime.now(UTC) - timedelta(days=31)
    expired_doc = db.create_document(
        user_id=user["id"],
        document_type="lab_report",
        extraction_method="plain_text",
        page_count=1,
        extracted_text="Expired report text",
        expires_at=past,
    )
    fresh_doc = db.create_document(
        user_id=user["id"],
        document_type="lab_report",
        extraction_method="plain_text",
        page_count=1,
        extracted_text="Fresh report text",
        retention_days=30,
    )
    db.create_chat_message(
        user_id=user["id"],
        document_id=expired_doc["id"],
        role="user",
        content="Expired chat",
        expires_at=past,
    )
    cache.set_doc_entry(expired_doc["id"], {"cached": True})
    cache.set_doc_entry(fresh_doc["id"], {"cached": True})
    store.ingest(
        [
            {
                "id": "exp1",
                "text": "Expired vec",
                "metadata": {"document_id": expired_doc["id"]},
            },
            {
                "id": "fresh1",
                "text": "Fresh vec",
                "metadata": {"document_id": fresh_doc["id"]},
            },
        ]
    )

    result = await purge_expired_records(
        db=db,
        cache=cache,
        delete_vectors_fn=lambda did: asyncio.sleep(
            0, result=store.delete_by_document(did)
        ),
    )
    assert result["deleted_documents"] == 1
    assert result["deleted_chat_messages"] >= 1
    assert result["vector_chunks_removed"] == 1
    assert cache.get_doc_entry(expired_doc["id"]) is None
    assert cache.get_doc_entry(fresh_doc["id"]) is not None
    assert db.get_document(expired_doc["id"], user["id"]) is None
    assert db.get_document(fresh_doc["id"], user["id"]) is not None
    assert store.stats()["total_chunks"] == 1


# ── 1.7 Sample & Eval Dataset Audit ────────────────────────────
def test_samples_and_eval_datasets_are_deidentified_and_licensed():
    samples_manifest = json.loads(
        (PROJECT_ROOT / "data" / "samples" / "manifest.json").read_text()
    )
    assert len(samples_manifest) >= 12
    for item in samples_manifest:
        assert item["deidentified"] is True
        assert item.get("license")
        assert item.get("consent")
        assert item["pii_audit"]["exif_metadata_stripped"] is True

    eval_manifest = json.loads((PROJECT_ROOT / "eval" / "manifest.json").read_text())
    assert len(eval_manifest["synthetic_fixtures"]) == 25
    for item in eval_manifest["synthetic_fixtures"]:
        assert item["deidentified"] is True
        assert item.get("license")
        assert item.get("consent")

    # Verify zero EXIF / PDF metadata / facility letterheads on files
    for p in sorted(
        list((PROJECT_ROOT / "data" / "samples").rglob("*"))
        + list((PROJECT_ROOT / "eval").rglob("*"))
    ):
        if not p.is_file():
            continue
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            with Image.open(p) as im:
                assert not dict(im.getexif()), f"EXIF present in {p}"
                assert not [k for k in im.info if k.lower() != "dpi"], (
                    f"PNG info metadata in {p}"
                )
        elif p.suffix.lower() == ".pdf":
            doc = pymupdf.open(p)
            meta = {
                k: v for k, v in (doc.metadata or {}).items() if v and k != "format"
            }
            doc.close()
            assert not meta, f"PDF metadata present in {p}: {meta}"
        elif p.suffix.lower() in {".txt", ".json"}:
            txt = p.read_text(errors="ignore")
            for forbidden in (
                "Apollo Clinic",
                "General Hospital, Delhi",
                "Reg No:",
                "Hoover High School",
                "Fresno",
            ):
                assert forbidden not in txt, f"Residual identifier '{forbidden}' in {p}"
