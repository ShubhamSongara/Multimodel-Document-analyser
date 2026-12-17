"""Unit tests for logging redaction and centralized exception handling."""

import logging

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.core.exceptions import (
    AuthenticationError,
    AuthorizationError,
    DatabaseError,
    ResourceNotFoundError,
    register_exception_handlers,
)
from app.core.logging import SensitiveDataFilter


def test_sensitive_data_filter_redacts_secrets() -> None:
    """SensitiveDataFilter should mask tokens, passwords, and DB credentials."""
    log_filter = SensitiveDataFilter()
    record = logging.LogRecord(
        name="app.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=(
            "Authorization: Bearer super-secret-jwt "
            "password=mysecretpass "
            "postgresql+psycopg://postgres:dbpass@localhost:5432/document_rag"
        ),
        args=(),
        exc_info=None,
    )

    assert log_filter.filter(record) is True
    assert "super-secret-jwt" not in record.msg
    assert "mysecretpass" not in record.msg
    assert "dbpass" not in record.msg
    assert "[REDACTED]" in record.msg


def test_validation_error_structure_does_not_leak_input() -> None:
    """Validation errors should use the standard error envelope without echoing raw input."""
    app = FastAPI()
    register_exception_handlers(app)

    class Payload(BaseModel):
        count: int
        secret_field: str

    @app.post("/test-validate")
    async def validate_endpoint(payload: Payload) -> dict[str, int]:
        return {"count": payload.count}

    client = TestClient(app, raise_server_exceptions=False)
    response = client.post(
        "/test-validate",
        json={"count": "not-an-int", "secret_field": "super-secret-value"},
    )

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert body["error"]["message"] == "Request validation failed."
    assert isinstance(body["error"]["details"], list)
    assert "super-secret-value" not in response.text
    assert "not-an-int" not in response.text


def test_unhandled_exception_does_not_expose_internals() -> None:
    """Unexpected exceptions must return HTTP 500 without stack traces or internal details."""
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/test-crash")
    async def crash_endpoint() -> None:
        raise RuntimeError("Internal secret DB detail: password=1234")

    client = TestClient(app, raise_server_exceptions=False)
    response = client.get("/test-crash")

    assert response.status_code == 500
    body = response.json()
    assert body == {
        "error": {
            "code": "INTERNAL_SERVER_ERROR",
            "message": "An unexpected internal server error occurred.",
        }
    }
    assert "RuntimeError" not in response.text
    assert "1234" not in response.text


def test_domain_exceptions_return_expected_status_and_headers() -> None:
    """Custom AppException subclasses should map to expected HTTP codes and headers."""
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/auth-fail")
    async def auth_fail() -> None:
        raise AuthenticationError()

    @app.get("/forbidden")
    async def forbidden() -> None:
        raise AuthorizationError()

    @app.get("/missing")
    async def missing() -> None:
        raise ResourceNotFoundError()

    @app.get("/db-down")
    async def db_down() -> None:
        raise DatabaseError()

    client = TestClient(app, raise_server_exceptions=False)

    r1 = client.get("/auth-fail")
    assert r1.status_code == 401
    assert r1.headers.get("WWW-Authenticate") == "Bearer"
    assert r1.json()["error"]["code"] == "AUTHENTICATION_ERROR"

    r2 = client.get("/forbidden")
    assert r2.status_code == 403
    assert r2.json()["error"]["code"] == "AUTHORIZATION_ERROR"

    r3 = client.get("/missing")
    assert r3.status_code == 404
    assert r3.json()["error"]["code"] == "RESOURCE_NOT_FOUND"

    r4 = client.get("/db-down")
    assert r4.status_code == 503
    assert r4.json()["error"]["code"] == "DATABASE_ERROR"
