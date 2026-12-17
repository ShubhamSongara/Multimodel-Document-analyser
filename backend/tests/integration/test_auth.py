"""Integration tests for registration, login, /me, authorization dependencies, and CSRF."""

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.core.security import create_access_token
from app.database.base import Base
from app.database.dependencies import get_db
from app.dependencies.auth import get_current_active_user, get_current_user
from app.main import create_app
from app.models.refresh_token import RefreshToken
from app.models.user import User


@pytest.fixture
def auth_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[FastAPI, sessionmaker[Session]]]:
    """Create an isolated SQLite database and FastAPI app for auth integration tests."""
    db_file = tmp_path / "auth_test.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )

    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql+psycopg://test_user:test_pass@localhost:5432/test_db",
    )
    monkeypatch.setenv("JWT_SECRET_KEY", "integration-test-jwt-secret-key-32-chars")
    monkeypatch.setenv("FRONTEND_ORIGINS", "http://localhost:5173")
    get_settings.cache_clear()

    app = create_app()

    def override_get_db() -> Generator[Session]:
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    # Test-only protected route to verify get_current_user / get_current_active_user directly.
    @app.get("/_test/protected")
    async def _protected_route(user: User = Depends(get_current_active_user)) -> dict[str, str]:
        return {"user_id": str(user.id)}

    @app.get("/_test/current-user")
    async def _current_user_route(user: User = Depends(get_current_user)) -> dict[str, str]:
        return {"user_id": str(user.id)}

    try:
        yield app, session_factory
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
        get_settings.cache_clear()


@pytest.fixture
def auth_client(
    auth_env: tuple[FastAPI, sessionmaker[Session]],
) -> Generator[TestClient]:
    """Provide TestClient bound to the isolated auth app."""
    app, _ = auth_env
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def test_register_success_and_duplicate_handling(
    auth_client: TestClient,
    auth_env: tuple[FastAPI, sessionmaker[Session]],
) -> None:
    """Registration should create a user with Argon2 hash and reject case-variant duplicates."""
    _, session_factory = auth_env
    res = auth_client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Alice   Example",
            "email": "Alice@Example.COM",
            "password": "StrongPassword123!",
        },
    )
    assert res.status_code == 201
    body = res.json()
    assert body["email"] == "alice@example.com"
    assert body["full_name"] == "Alice Example"
    assert body["is_active"] is True
    assert body["is_verified"] is False
    assert "hashed_password" not in body
    assert "password" not in body

    with session_factory() as db:
        user = db.scalar(select(User).where(User.email == "alice@example.com"))
        assert user is not None
        assert user.hashed_password.startswith("$argon2")
        assert user.hashed_password != "StrongPassword123!"

    dup_res = auth_client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Alice Duplicate",
            "email": "alice@example.com",
            "password": "AnotherStrongPassword1!",
        },
    )
    assert dup_res.status_code == 409


def test_register_validation_errors(auth_client: TestClient) -> None:
    """Registration must reject invalid email, missing fields, and weak passwords."""
    bad_email = auth_client.post(
        "/api/v1/auth/register",
        json={"full_name": "Bob", "email": "not-an-email", "password": "StrongPassword123!"},
    )
    assert bad_email.status_code == 422

    short_pw = auth_client.post(
        "/api/v1/auth/register",
        json={"full_name": "Bob", "email": "bob@example.com", "password": "123"},
    )
    assert short_pw.status_code == 422

    missing = auth_client.post("/api/v1/auth/register", json={"email": "bob@example.com"})
    assert missing.status_code == 422


def test_login_success_cookie_flags_and_failures(
    auth_client: TestClient,
    auth_env: tuple[FastAPI, sessionmaker[Session]],
) -> None:
    """Login should issue JWT, set HttpOnly cookie, store hashed token, and reject bad logins."""
    _, session_factory = auth_env
    auth_client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Jane Doe",
            "email": "jane@example.com",
            "password": "StrongPassword123!",
        },
    )

    # Wrong password & unknown email return generic 401
    wrong_pw = auth_client.post(
        "/api/v1/auth/login",
        json={"email": "jane@example.com", "password": "WrongPassword!"},
    )
    assert wrong_pw.status_code == 401

    unknown = auth_client.post(
        "/api/v1/auth/login",
        json={"email": "nobody@example.com", "password": "StrongPassword123!"},
    )
    assert unknown.status_code == 401
    assert wrong_pw.json()["error"]["message"] == unknown.json()["error"]["message"]

    # Successful login
    login_res = auth_client.post(
        "/api/v1/auth/login",
        json={"email": "JANE@example.com", "password": "StrongPassword123!"},
    )
    assert login_res.status_code == 200
    data = login_res.json()
    assert data["token_type"] == "bearer"
    assert data["access_token"]
    assert data["user"]["email"] == "jane@example.com"
    assert "hashed_password" not in data["user"]

    set_cookie_header = login_res.headers.get("set-cookie", "")
    assert "refresh_token=" in set_cookie_header
    assert "HttpOnly" in set_cookie_header
    assert "SameSite=lax" in set_cookie_header
    assert "Path=/api/v1/auth" in set_cookie_header

    raw_cookie = login_res.cookies.get("refresh_token")
    assert raw_cookie is not None
    with session_factory() as db:
        tokens = db.scalars(select(RefreshToken)).all()
        assert len(tokens) == 1
        assert tokens[0].token_hash != raw_cookie
        assert len(tokens[0].token_hash) == 64


def test_login_and_me_reject_inactive_user_and_invalid_tokens(
    auth_client: TestClient,
    auth_env: tuple[FastAPI, sessionmaker[Session]],
) -> None:
    """Inactive users and invalid/missing Bearer tokens must be rejected properly."""
    _, session_factory = auth_env
    reg = auth_client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Inactive User",
            "email": "inactive@example.com",
            "password": "StrongPassword123!",
        },
    )
    user_id = reg.json()["id"]

    # Unauthenticated /me and protected endpoint
    unauth = auth_client.get("/api/v1/auth/me")
    assert unauth.status_code == 401
    assert unauth.headers.get("www-authenticate") == "Bearer"

    bad_tok = auth_client.get(
        "/_test/protected",
        headers={"Authorization": "Bearer invalid.jwt.token"},
    )
    assert bad_tok.status_code == 401

    # Valid login while active
    login_res = auth_client.post(
        "/api/v1/auth/login",
        json={"email": "inactive@example.com", "password": "StrongPassword123!"},
    )
    access_token = login_res.json()["access_token"]

    me_ok = auth_client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {access_token}"},
    )
    assert me_ok.status_code == 200
    assert me_ok.json()["email"] == "inactive@example.com"

    import uuid

    with session_factory() as db:
        user = db.get(User, uuid.UUID(user_id))
        assert user is not None
        user.is_active = False
        db.commit()

    # Inactive user login rejected
    login_inactive = auth_client.post(
        "/api/v1/auth/login",
        json={"email": "inactive@example.com", "password": "StrongPassword123!"},
    )
    assert login_inactive.status_code == 401

    # Inactive user rejected on /me and protected route with 403
    me_inactive = auth_client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {access_token}"},
    )
    assert me_inactive.status_code == 403

    # Nonexistent user token rejected with 401
    ghost_token = create_access_token(uuid.uuid4(), get_settings())
    ghost_res = auth_client.get(
        "/_test/current-user",
        headers={"Authorization": f"Bearer {ghost_token}"},
    )
    assert ghost_res.status_code == 401


def test_csrf_origin_validation_on_cookie_endpoints(auth_client: TestClient) -> None:
    """Cookie-authenticated endpoints must reject untrusted Origins with 403."""
    bad_refresh = auth_client.post(
        "/api/v1/auth/refresh",
        headers={"Origin": "https://evil.example.com"},
    )
    assert bad_refresh.status_code == 403

    bad_logout = auth_client.post(
        "/api/v1/auth/logout",
        headers={"Origin": "https://evil.example.com"},
    )
    assert bad_logout.status_code == 403
