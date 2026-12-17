"""Integration tests for FastAPI startup, health checks, CORS, and OpenAPI docs."""

from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from app.database.dependencies import get_db_engine


def test_health_endpoint_returns_200(client: TestClient) -> None:
    """GET /health should return HTTP 200 with ok status."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readiness_endpoint_returns_200_when_db_available(
    test_app: FastAPI,
    client: TestClient,
) -> None:
    """GET /health/ready should return HTTP 200 when PostgreSQL connectivity succeeds."""
    mock_connection = MagicMock()
    mock_engine = MagicMock()
    mock_engine.connect.return_value.__enter__.return_value = mock_connection

    test_app.dependency_overrides[get_db_engine] = lambda: mock_engine
    try:
        response = client.get("/health/ready")
    finally:
        test_app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "checks": {"database": "ok"}}
    mock_connection.execute.assert_called_once()


def test_readiness_endpoint_returns_503_when_db_unavailable(
    test_app: FastAPI,
    client: TestClient,
) -> None:
    """GET /health/ready should return HTTP 503 without leaking DB details when DB is down."""
    mock_engine = MagicMock()
    mock_engine.connect.side_effect = OperationalError(
        "SELECT 1",
        {},
        Exception("connection refused to postgresql+psycopg://test_user:test_pass@localhost:5432"),
    )

    test_app.dependency_overrides[get_db_engine] = lambda: mock_engine
    try:
        response = client.get("/health/ready")
    finally:
        test_app.dependency_overrides.clear()

    assert response.status_code == 503
    assert response.json() == {
        "status": "unavailable",
        "checks": {"database": "unavailable"},
    }
    assert "test_user" not in response.text
    assert "test_pass" not in response.text
    assert "OperationalError" not in response.text


def test_cors_allows_configured_origin(client: TestClient) -> None:
    """Configured frontend origin should receive CORS allow-origin header."""
    response = client.options(
        "/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_cors_rejects_unconfigured_origin(client: TestClient) -> None:
    """Unconfigured origin should not receive allow-origin header."""
    response = client.options(
        "/health",
        headers={
            "Origin": "https://malicious.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert "access-control-allow-origin" not in response.headers


def test_docs_and_openapi_load_without_secrets(client: TestClient) -> None:
    """Swagger UI (/docs) and OpenAPI schema should load and expose health routes safely."""
    docs_response = client.get("/docs")
    assert docs_response.status_code == 200

    openapi_response = client.get("/openapi.json")
    assert openapi_response.status_code == 200
    schema = openapi_response.json()
    assert "/health" in schema["paths"]
    assert "/health/ready" in schema["paths"]
    assert "test-only-jwt-secret-key" not in openapi_response.text
    assert "test_pass" not in openapi_response.text
