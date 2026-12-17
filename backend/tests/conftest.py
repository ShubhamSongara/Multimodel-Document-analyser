"""Shared pytest fixtures for backend unit and integration tests."""

from collections.abc import Generator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import create_app


@pytest.fixture
def test_app(monkeypatch: pytest.MonkeyPatch) -> Generator[FastAPI]:
    """Create an isolated FastAPI application instance with test environment variables."""
    monkeypatch.setenv("APP_NAME", "Multimodal RAG Document Analyser Test")
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("DEBUG", "false")
    monkeypatch.setenv("API_V1_PREFIX", "/api/v1")
    monkeypatch.setenv("API_VERSION", "0.1.0")
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql+psycopg://test_user:test_pass@localhost:5432/test_db",
    )
    monkeypatch.setenv("JWT_SECRET_KEY", "test-only-jwt-secret-key-at-least-32-chars")
    monkeypatch.setenv("FRONTEND_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    monkeypatch.setenv("LOG_LEVEL", "INFO")

    get_settings.cache_clear()
    application = create_app()
    yield application
    get_settings.cache_clear()


@pytest.fixture
def client(test_app: FastAPI) -> Generator[TestClient]:
    """Provide a FastAPI TestClient with lifespan management."""
    with TestClient(test_app, raise_server_exceptions=False) as test_client:
        yield test_client
