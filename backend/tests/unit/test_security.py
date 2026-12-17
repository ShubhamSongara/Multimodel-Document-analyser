"""Unit tests for Argon2 password hashing, PyJWT access tokens, and opaque refresh tokens."""

import uuid
from datetime import UTC, datetime, timedelta

import jwt
import pytest

from app.core.config import Settings
from app.core.exceptions import AuthenticationError
from app.core.security import (
    MAX_PASSWORD_LENGTH,
    create_access_token,
    decode_access_token,
    generate_refresh_token,
    hash_password,
    hash_refresh_token,
    verify_password,
)


def _test_settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        DATABASE_URL="postgresql+psycopg://user:pass@localhost:5432/document_rag",
        JWT_SECRET_KEY="unit-test-jwt-secret-key-at-least-32-chars",
        JWT_ALGORITHM="HS256",
        ACCESS_TOKEN_EXPIRE_MINUTES=15,
        REFRESH_TOKEN_EXPIRE_DAYS=7,
    )


def test_argon2_password_hashing_and_verification() -> None:
    """Passwords should be hashed with Argon2 and verified accurately."""
    plain = "StrongPass123!"
    hashed = hash_password(plain)

    assert hashed != plain
    assert hashed.startswith("$argon2")
    assert verify_password(plain, hashed) is True
    assert verify_password("WrongPass123!", hashed) is False


def test_malformed_and_oversized_passwords_handled_safely() -> None:
    """Malformed hashes and oversized passwords should never raise or verify true."""
    assert verify_password("StrongPass123!", "not-a-valid-argon2-hash") is False
    assert verify_password("", "$argon2id$v=19$m=65536,t=3,p=4$invalid") is False
    assert verify_password("a" * (MAX_PASSWORD_LENGTH + 1), "anything") is False

    with pytest.raises(ValueError):
        hash_password("short")
    with pytest.raises(ValueError):
        hash_password("a" * (MAX_PASSWORD_LENGTH + 1))


def test_access_token_create_and_decode() -> None:
    """Valid access tokens should decode with expected sub and type claims."""
    settings = _test_settings()
    user_id = uuid.uuid4()
    token = create_access_token(user_id, settings)

    payload = decode_access_token(token, settings)
    assert payload["sub"] == str(user_id)
    assert payload["type"] == "access"
    assert "iat" in payload
    assert "exp" in payload


def test_access_token_rejects_invalid_signature_expired_malformed_and_wrong_type() -> None:
    """decode_access_token must reject tampered, expired, malformed, and non-access tokens."""
    settings = _test_settings()
    user_id = str(uuid.uuid4())
    secret = settings.JWT_SECRET_KEY.get_secret_value()

    # Wrong signature
    bad_sig = jwt.encode(
        {
            "sub": user_id,
            "iat": int(datetime.now(UTC).timestamp()),
            "exp": int((datetime.now(UTC) + timedelta(minutes=10)).timestamp()),
            "type": "access",
        },
        "completely-different-secret-key-123456",
        algorithm="HS256",
    )
    with pytest.raises(AuthenticationError):
        decode_access_token(bad_sig, settings)

    # Expired token
    expired = jwt.encode(
        {
            "sub": user_id,
            "iat": int((datetime.now(UTC) - timedelta(minutes=20)).timestamp()),
            "exp": int((datetime.now(UTC) - timedelta(minutes=5)).timestamp()),
            "type": "access",
        },
        secret,
        algorithm="HS256",
    )
    with pytest.raises(AuthenticationError):
        decode_access_token(expired, settings)

    # Malformed token
    with pytest.raises(AuthenticationError):
        decode_access_token("not.a.jwt", settings)

    # Wrong token type
    wrong_type = jwt.encode(
        {
            "sub": user_id,
            "iat": int(datetime.now(UTC).timestamp()),
            "exp": int((datetime.now(UTC) + timedelta(minutes=10)).timestamp()),
            "type": "refresh",
        },
        secret,
        algorithm="HS256",
    )
    with pytest.raises(AuthenticationError):
        decode_access_token(wrong_type, settings)

    # Non-UUID sub
    bad_sub = jwt.encode(
        {
            "sub": "not-a-uuid",
            "iat": int(datetime.now(UTC).timestamp()),
            "exp": int((datetime.now(UTC) + timedelta(minutes=10)).timestamp()),
            "type": "access",
        },
        secret,
        algorithm="HS256",
    )
    with pytest.raises(AuthenticationError):
        decode_access_token(bad_sub, settings)


def test_opaque_refresh_token_generation_and_hashing() -> None:
    """Generated refresh tokens should be high-entropy and SHA-256 hashed."""
    t1 = generate_refresh_token()
    t2 = generate_refresh_token()
    assert t1 != t2
    assert len(t1) >= 48

    h1 = hash_refresh_token(t1)
    assert len(h1) == 64
    assert h1 == hash_refresh_token(t1)
    assert h1 != t1
