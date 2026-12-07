"""
Integration tests for service health endpoints across all microservices.
Loads each service under an isolated package namespace so `app.*` imports never collide.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import types

import pytest
from httpx import ASGITransport, AsyncClient

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent.parent


def load_service_app(pkg_name: str, service_rel_dir: str):
    app_dir = PROJECT_ROOT / service_rel_dir / "app"
    pkg_app_name = f"{pkg_name}_app"

    # Register isolated synthetic package `<pkg_name>_app` pointing to `<service>/app`
    pkg = types.ModuleType(pkg_app_name)
    pkg.__path__ = [str(app_dir)]  # type: ignore[attr-defined]
    pkg.__package__ = pkg_app_name
    sys.modules[pkg_app_name] = pkg

    main_path = app_dir / "main.py"
    spec = importlib.util.spec_from_file_location(
        f"{pkg_app_name}.main",
        str(main_path),
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {main_path}")
    module = importlib.util.module_from_spec(spec)
    module.__package__ = pkg_app_name
    sys.modules[f"{pkg_app_name}.main"] = module
    spec.loader.exec_module(module)
    return module.app


backend_app = load_service_app("backend", "services/backend-api")
vision_app = load_service_app("vision", "services/vision")
extraction_app = load_service_app("extraction", "services/extraction")
rag_app = load_service_app("rag", "services/rag")


@pytest.mark.asyncio
async def test_vision_health():
    async with AsyncClient(
        transport=ASGITransport(app=vision_app), base_url="http://test"
    ) as client:
        response = await client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"
        assert response.json()["service"] == "vision"


@pytest.mark.asyncio
async def test_extraction_health():
    async with AsyncClient(
        transport=ASGITransport(app=extraction_app), base_url="http://test"
    ) as client:
        response = await client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"
        assert response.json()["service"] == "extraction"


@pytest.mark.asyncio
async def test_rag_health():
    async with AsyncClient(
        transport=ASGITransport(app=rag_app), base_url="http://test"
    ) as client:
        response = await client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"
        assert response.json()["service"] == "rag"


@pytest.mark.asyncio
async def test_backend_health():
    async with AsyncClient(
        transport=ASGITransport(app=backend_app), base_url="http://test"
    ) as client:
        response = await client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"
        assert response.json()["service"] == "backend"
