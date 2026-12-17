"""Security utilities: Argon2 password hashing, PyJWT access tokens, opaque refresh tokens."""

import hashlib
import secrets
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlparse

import jwt
from fastapi import Request, Response
from pwdlib import PasswordHash
from pwdlib.exceptions import UnknownHashError
from pwdlib.hashers.argon2 import Argon2Hasher

from app.core.config import Settings, get_settings
from app.core.exceptions import AuthenticationError, AuthorizationError

MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128

_password_hasher = PasswordHash((Argon2Hasher(),))


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(UTC)


def normalize_email(email: str) -> str:
    """Normalize email addresses consistently for storage and lookup."""
    return email.strip().lower()


def hash_password(password: str) -> str:
    """Hash a plain-text password using Argon2."""
    if len(password) < MIN_PASSWORD_LENGTH or len(password) > MAX_PASSWORD_LENGTH:
        raise ValueError(
            f"Password must be between {MIN_PASSWORD_LENGTH} and {MAX_PASSWORD_LENGTH} characters."
        )
    return _password_hasher.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plain-text password against an Argon2 hash safely."""
    if not plain_password or not hashed_password or len(plain_password) > MAX_PASSWORD_LENGTH:
        return False
    try:
        return _password_hasher.verify(plain_password, hashed_password)
    except (UnknownHashError, ValueError, TypeError):
        return False


def create_access_token(
    subject: str | uuid.UUID,
    settings: Settings | None = None,
) -> str:
    """Create a signed short-lived JWT access token."""
    cfg = settings or get_settings()
    now = utc_now()
    expires_at = now + timedelta(minutes=cfg.ACCESS_TOKEN_EXPIRE_MINUTES)
    payload: dict[str, Any] = {
        "sub": str(subject),
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
        "type": "access",
    }
    return jwt.encode(
        payload,
        cfg.JWT_SECRET_KEY.get_secret_value(),
        algorithm=cfg.JWT_ALGORITHM,
    )


def decode_access_token(
    token: str,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Validate and decode a JWT access token."""
    cfg = settings or get_settings()
    try:
        payload: dict[str, Any] = jwt.decode(
            token,
            cfg.JWT_SECRET_KEY.get_secret_value(),
            algorithms=[cfg.JWT_ALGORITHM],
            options={"require": ["sub", "exp", "iat", "type"]},
        )
    except jwt.InvalidTokenError as exc:
        raise AuthenticationError("Invalid or expired access token.") from exc

    if payload.get("type") != "access":
        raise AuthenticationError("Invalid access token type.")

    try:
        uuid.UUID(str(payload["sub"]))
    except ValueError as exc:
        raise AuthenticationError("Invalid access token subject.") from exc

    return payload


def generate_refresh_token() -> str:
    """Generate a high-entropy opaque refresh token."""
    return secrets.token_urlsafe(48)


def hash_refresh_token(raw_token: str) -> str:
    """Compute a deterministic SHA-256 hex digest for an opaque refresh token."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def set_refresh_cookie(
    response: Response,
    raw_token: str,
    settings: Settings | None = None,
) -> None:
    """Attach the opaque refresh token as an HttpOnly cookie."""
    cfg = settings or get_settings()
    response.set_cookie(
        key=cfg.AUTH_COOKIE_NAME,
        value=raw_token,
        max_age=cfg.REFRESH_TOKEN_EXPIRE_DAYS * 86400,
        path=cfg.AUTH_COOKIE_PATH,
        domain=cfg.AUTH_COOKIE_DOMAIN,
        secure=cfg.COOKIE_SECURE,
        httponly=cfg.COOKIE_HTTP_ONLY,
        samesite=cfg.COOKIE_SAME_SITE,
    )


def clear_refresh_cookie(
    response: Response,
    settings: Settings | None = None,
) -> None:
    """Clear the refresh token cookie using matching path, domain, and security flags."""
    cfg = settings or get_settings()
    response.delete_cookie(
        key=cfg.AUTH_COOKIE_NAME,
        path=cfg.AUTH_COOKIE_PATH,
        domain=cfg.AUTH_COOKIE_DOMAIN,
        secure=cfg.COOKIE_SECURE,
        httponly=cfg.COOKIE_HTTP_ONLY,
        samesite=cfg.COOKIE_SAME_SITE,
    )


def validate_csrf_origin(
    request: Request,
    settings: Settings | None = None,
) -> None:
    """Validate Origin/Referer against trusted frontend origins for cookie endpoints."""
    cfg = settings or get_settings()
    if not cfg.CSRF_ORIGIN_VALIDATION:
        return

    origin = request.headers.get("origin")
    referer = request.headers.get("referer")
    candidate = origin or referer

    if not candidate:
        return

    parsed = urlparse(candidate)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise AuthorizationError("Invalid request origin.")

    normalized_origin = f"{parsed.scheme}://{parsed.netloc}"
    if normalized_origin not in cfg.FRONTEND_ORIGINS:
        raise AuthorizationError("Untrusted request origin.")
