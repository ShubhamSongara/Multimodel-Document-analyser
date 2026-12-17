"""Integration tests for refresh token rotation, reuse detection, logout, and concurrency."""

from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.core.security import hash_refresh_token, utc_now
from app.database.base import Base
from app.database.dependencies import get_db
from app.main import create_app
from app.models.refresh_token import RefreshToken
from app.models.user import User


@pytest.fixture
def refresh_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[FastAPI, sessionmaker[Session]]]:
    """Isolated SQLite DB and FastAPI app for refresh-token lifecycle tests."""
    db_file = tmp_path / "refresh_test.db"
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
    monkeypatch.setenv("JWT_SECRET_KEY", "refresh-test-jwt-secret-key-at-least-32-chars")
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

    try:
        yield app, session_factory
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
        get_settings.cache_clear()


def _register_and_login(
    client: TestClient,
    email: str = "user@example.com",
    password: str = "StrongPassword123!",
) -> tuple[str, str]:
    client.post(
        "/api/v1/auth/register",
        json={"full_name": "Test User", "email": email, "password": password},
    )
    res = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert res.status_code == 200
    cookie = res.cookies.get("refresh_token")
    assert cookie is not None
    return res.json()["access_token"], cookie


def test_refresh_rotation_and_reuse_detection(
    refresh_env: tuple[FastAPI, sessionmaker[Session]],
) -> None:
    """Rotating a token revokes the old one; reusing an old token revokes the entire family."""
    app, session_factory = refresh_env
    with TestClient(app, raise_server_exceptions=False) as client:
        _, first_cookie = _register_and_login(client)

        # Rotate token
        r1 = client.post(
            "/api/v1/auth/refresh",
            headers={"Origin": "http://localhost:5173"},
            cookies={"refresh_token": first_cookie},
        )
        assert r1.status_code == 200
        assert r1.json()["access_token"]
        second_cookie = r1.cookies.get("refresh_token")
        assert second_cookie is not None
        assert second_cookie != first_cookie

        with session_factory() as db:
            old_row = db.scalar(
                select(RefreshToken).where(
                    RefreshToken.token_hash == hash_refresh_token(first_cookie)
                )
            )
            new_row = db.scalar(
                select(RefreshToken).where(
                    RefreshToken.token_hash == hash_refresh_token(second_cookie)
                )
            )
            assert old_row is not None and old_row.revoked_at is not None
            assert new_row is not None and new_row.revoked_at is None
            assert old_row.replaced_by_token_id == new_row.id
            assert old_row.token_family_id == new_row.token_family_id

        # Reuse old (first) token -> triggers family revocation
        reuse = client.post(
            "/api/v1/auth/refresh",
            cookies={"refresh_token": first_cookie},
        )
        assert reuse.status_code == 401
        assert "refresh_token=\"\"" in reuse.headers.get("set-cookie", "")

        # Now even the second (previously active) token in the same family is revoked
        after_reuse = client.post(
            "/api/v1/auth/refresh",
            cookies={"refresh_token": second_cookie},
        )
        assert after_reuse.status_code == 401


def test_expired_invalid_missing_and_inactive_refresh_rejected(
    refresh_env: tuple[FastAPI, sessionmaker[Session]],
) -> None:
    """Expired, invalid, missing, and inactive-user refresh attempts must fail with 401."""
    app, session_factory = refresh_env
    with TestClient(app, raise_server_exceptions=False) as client:
        _, cookie = _register_and_login(client)

        # Missing cookie (use fresh cookie jar)
        with TestClient(app, raise_server_exceptions=False) as clean_client:
            assert clean_client.post("/api/v1/auth/refresh").status_code == 401

        # Invalid cookie
        assert (
            client.post(
                "/api/v1/auth/refresh",
                cookies={"refresh_token": "totally-fake-token"},
            ).status_code
            == 401
        )

        # Expired cookie
        with session_factory() as db:
            row = db.scalar(
                select(RefreshToken).where(
                    RefreshToken.token_hash == hash_refresh_token(cookie)
                )
            )
            assert row is not None
            row.expires_at = utc_now() - timedelta(minutes=1)
            db.commit()

        assert (
            client.post(
                "/api/v1/auth/refresh",
                cookies={"refresh_token": cookie},
            ).status_code
            == 401
        )

        # Inactive user
        _, active_cookie = _register_and_login(client, email="second@example.com")
        with session_factory() as db:
            user = db.scalar(select(User).where(User.email == "second@example.com"))
            assert user is not None
            user.is_active = False
            db.commit()

        assert (
            client.post(
                "/api/v1/auth/refresh",
                cookies={"refresh_token": active_cookie},
            ).status_code
            == 401
        )


def test_logout_revokes_only_current_session_and_is_idempotent(
    refresh_env: tuple[FastAPI, sessionmaker[Session]],
) -> None:
    """Logout should revoke only the current session, clear cookie, and leave others valid."""
    app, _ = refresh_env
    with TestClient(app, raise_server_exceptions=False) as client:
        _, session_a = _register_and_login(client, email="multi@example.com")
        login_b = client.post(
            "/api/v1/auth/login",
            json={"email": "multi@example.com", "password": "StrongPassword123!"},
        )
        session_b = login_b.cookies.get("refresh_token")
        assert session_b is not None

        # Logout session A
        out = client.post(
            "/api/v1/auth/logout",
            headers={"Origin": "http://localhost:5173"},
            cookies={"refresh_token": session_a},
        )
        assert out.status_code == 200
        assert "refresh_token=\"\"" in out.headers.get("set-cookie", "")

        # Repeated logout & missing cookie logout are idempotent
        assert (
            client.post(
                "/api/v1/auth/logout",
                cookies={"refresh_token": session_a},
            ).status_code
            == 200
        )
        assert client.post("/api/v1/auth/logout").status_code == 200

        # Session A cannot refresh
        assert (
            client.post(
                "/api/v1/auth/refresh",
                cookies={"refresh_token": session_a},
            ).status_code
            == 401
        )

        # Session B remains valid
        ref_b = client.post(
            "/api/v1/auth/refresh",
            cookies={"refresh_token": session_b},
        )
        assert ref_b.status_code == 200


def test_concurrent_refresh_attempts_allow_at_most_one_success(
    refresh_env: tuple[FastAPI, sessionmaker[Session]],
) -> None:
    """Two simultaneous refresh requests with the same token cannot both succeed."""
    app, _ = refresh_env
    with TestClient(app, raise_server_exceptions=False) as setup_client:
        _, cookie = _register_and_login(setup_client, email="concurrent@example.com")

    def attempt_refresh() -> int:
        with TestClient(app, raise_server_exceptions=False) as worker_client:
            res = worker_client.post(
                "/api/v1/auth/refresh",
                cookies={"refresh_token": cookie},
            )
            return res.status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(attempt_refresh)
        f2 = pool.submit(attempt_refresh)
        statuses = sorted([f1.result(), f2.result()])

    assert statuses == [200, 401]
