import json
from io import BytesIO

import pytest
from app import main
from app.main import _parse_gemini_json
from fastapi import HTTPException, UploadFile
from starlette.datastructures import Headers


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
async def test_extract_prescription_legacy_fails_without_key(monkeypatch):
    monkeypatch.setenv("USE_LOCAL_LLM", "false")
    monkeypatch.setenv("USE_LEGACY_GEMINI", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    upload = UploadFile(filename="prescription.png", file=BytesIO(b"image bytes"))

    with pytest.raises(HTTPException) as exc_info:
        await main.extract_prescription(upload)

    assert exc_info.value.status_code == 503
    assert "GEMINI_API_KEY" in exc_info.value.detail


@pytest.mark.asyncio
async def test_extract_prescription_legacy_sends_image_to_gemini(monkeypatch):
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

    upload = UploadFile(
        filename="prescription.png",
        file=BytesIO(b"uploaded image bytes"),
        headers=Headers({"content-type": "image/png"}),
    )

    body = await main.extract_prescription(upload)
    if hasattr(body, "body"):
        body = json.loads(body.body)

    assert calls["api_key"] == "test-api-key"
    assert calls["model_name"] == "gemini-3.6-flash"
    assert calls["contents"][0] == {
        "mime_type": "image/png",
        "data": b"uploaded image bytes",
    }
    assert body["source"] == "gemini"
    assert body["medications"][0]["medicine_name"] == "TestMed"
