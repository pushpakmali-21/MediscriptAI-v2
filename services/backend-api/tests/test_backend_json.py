import json
from io import BytesIO

import pytest
from app import main
from app.main import _parse_gemini_json
from PIL import Image


def _make_valid_png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 64), color=(255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


async def _register_and_client_cookies(client) -> None:
    resp = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "gemini_tester@example.com",
            "password": "StrongPassword123!",
            "name": "Gemini Tester",
        },
    )
    assert resp.status_code == 201


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (
            '```json\n{"medications": [], "diagnoses": []}\n```',
            {"medications": [], "diagnoses": []},
        ),
        (
            '```JSON\r\n{"medications": [{"medicine_name": "A"}]}\r\n```',
            {"medications": [{"medicine_name": "A"}]},
        ),
        (
            '``` \n{"general_notes": "line 1\\nline 2"}\n```',
            {"general_notes": "line 1\nline 2"},
        ),
        (
            'Result:\n{"medications": [], "general_notes": "ok"}\nDone.',
            {"medications": [], "general_notes": "ok"},
        ),
    ],
)
def test_parse_gemini_json_from_fenced_or_surrounded_text(response, expected):
    assert _parse_gemini_json(response) == expected


def test_parse_gemini_json_rejects_non_object():
    with pytest.raises(TypeError, match="JSON object"):
        _parse_gemini_json("```json\n[]\n```")


@pytest.mark.asyncio
async def test_extract_prescription_legacy_requires_explicit_consent(monkeypatch):
    from httpx import ASGITransport, AsyncClient

    monkeypatch.setenv("USE_LOCAL_LLM", "false")
    monkeypatch.setenv("USE_LEGACY_GEMINI", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")
    png_bytes = _make_valid_png_bytes()

    async with AsyncClient(
        transport=ASGITransport(app=main.app), base_url="https://test"
    ) as client:
        await _register_and_client_cookies(client)
        resp = await client.post(
            "/api/v1/extract",
            files={"file": ("prescription.png", png_bytes, "image/png")},
        )

    assert resp.status_code == 403
    assert "consent" in resp.json()["detail"].lower()


@pytest.mark.asyncio
async def test_extract_prescription_legacy_fails_without_key(monkeypatch):
    from httpx import ASGITransport, AsyncClient

    monkeypatch.setenv("USE_LOCAL_LLM", "false")
    monkeypatch.setenv("USE_LEGACY_GEMINI", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    png_bytes = _make_valid_png_bytes()

    async with AsyncClient(
        transport=ASGITransport(app=main.app), base_url="https://test"
    ) as client:
        await _register_and_client_cookies(client)
        resp = await client.post(
            "/api/v1/extract",
            files={"file": ("prescription.png", png_bytes, "image/png")},
            data={"gemini_consent": "true"},
        )

    assert resp.status_code == 503
    assert "GEMINI_API_KEY" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_extract_prescription_legacy_sends_image_to_gemini(monkeypatch):
    from httpx import ASGITransport, AsyncClient

    calls = {}

    class FakeResponse:
        text = '```json\n{"medications": [{"medicine_name": "TestMed"}]}\n```'

    class FakeModels:
        async def generate_content(self, model, contents):
            calls["model_name"] = model
            calls["contents"] = contents
            return FakeResponse()

    class FakeAio:
        models = FakeModels()

    class FakeClient:
        def __init__(self, api_key):
            calls["api_key"] = api_key
            self.aio = FakeAio()

    class FakeGenai:
        Client = FakeClient

    class FakeTypes:
        class Part:
            @staticmethod
            def from_bytes(data, mime_type):
                return {"mime_type": mime_type, "data": data}

    monkeypatch.setattr(main, "genai", FakeGenai)
    monkeypatch.setattr(main, "types", FakeTypes)
    monkeypatch.setenv("USE_LOCAL_LLM", "false")
    monkeypatch.setenv("USE_LEGACY_GEMINI", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    png_bytes = _make_valid_png_bytes()

    async with AsyncClient(
        transport=ASGITransport(app=main.app), base_url="https://test"
    ) as client:
        await _register_and_client_cookies(client)
        resp = await client.post(
            "/api/v1/extract",
            files={"file": ("prescription.png", png_bytes, "image/png")},
            data={"gemini_consent": "true"},
        )

    assert resp.status_code == 200
    body = resp.json() if not hasattr(resp, "body") else json.loads(resp.body)
    assert calls["api_key"] == "test-api-key"
    assert calls["model_name"] == "gemini-3.6-flash"
    assert calls["contents"][0] == {
        "mime_type": "image/png",
        "data": png_bytes,
    }
    assert body["source"] == "gemini"
    assert body["medications"][0]["medicine_name"] == "TestMed"
