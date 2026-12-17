"""Authentication business logic: registration, login, rotation, reuse detection, logout."""

import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import AuthenticationError, ConflictError
from app.core.logging import get_logger
from app.core.security import (
    create_access_token,
    generate_refresh_token,
    hash_password,
    hash_refresh_token,
    normalize_email,
    utc_now,
    verify_password,
)
from app.models.user import User
from app.repositories.refresh_token_repository import RefreshTokenRepository
from app.repositories.user_repository import UserRepository
from app.schemas.auth import AuthResponse, LoginRequest, RegisterRequest, TokenResponse
from app.schemas.user import UserResponse

logger = get_logger(__name__)


def _ensure_utc(dt: datetime) -> datetime:
    """Normalize naive datetimes (e.g., from SQLite) to UTC-aware datetimes."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class AuthService:
    """Coordinates user authentication, JWT issuance, and refresh-token rotation."""

    def __init__(self, db: Session, settings: Settings | None = None) -> None:
        self._db = db
        self._settings = settings or get_settings()
        self._users = UserRepository(db)
        self._refresh_tokens = RefreshTokenRepository(db)

    def register(self, payload: RegisterRequest) -> UserResponse:
        """Register a new user account without creating a login session."""
        normalized_email = normalize_email(str(payload.email))
        if self._users.get_by_email(normalized_email) is not None:
            raise ConflictError("An account with this email already exists.")

        password_hash = hash_password(payload.password)
        try:
            user = self._users.create(
                full_name=payload.full_name,
                email=normalized_email,
                hashed_password=password_hash,
            )
            self._db.commit()
        except IntegrityError as exc:
            self._db.rollback()
            raise ConflictError("An account with this email already exists.") from exc

        logger.info("Registered new user account id=%s", user.id)
        return UserResponse.model_validate(user)

    def login(self, payload: LoginRequest) -> tuple[AuthResponse, str]:
        """Authenticate a user and issue an access token plus an opaque refresh token."""
        user = self._users.get_by_email(str(payload.email))
        if user is None or not verify_password(payload.password, user.hashed_password):
            raise AuthenticationError("Invalid email or password.")

        if not user.is_active:
            raise AuthenticationError("Invalid email or password.")

        raw_refresh_token = generate_refresh_token()
        token_hash = hash_refresh_token(raw_refresh_token)
        family_id = uuid.uuid4()
        expires_at = utc_now() + timedelta(days=self._settings.REFRESH_TOKEN_EXPIRE_DAYS)

        self._refresh_tokens.create(
            user_id=user.id,
            token_hash=token_hash,
            token_family_id=family_id,
            expires_at=expires_at,
        )
        self._db.commit()

        access_token = create_access_token(user.id, self._settings)
        auth_response = AuthResponse(
            access_token=access_token,
            token_type="bearer",
            expires_in=self._settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
            user=UserResponse.model_validate(user),
        )
        logger.info("User logged in id=%s", user.id)
        return auth_response, raw_refresh_token

    def refresh_session(self, raw_refresh_token: str | None) -> tuple[TokenResponse, str]:
        """Validate, rotate, and detect reuse for an opaque refresh token."""
        if not raw_refresh_token:
            raise AuthenticationError("Missing refresh token.")

        token_hash = hash_refresh_token(raw_refresh_token)
        token_record = self._refresh_tokens.get_by_token_hash(token_hash, for_update=True)
        if token_record is None:
            raise AuthenticationError("Invalid refresh token.")

        now = utc_now()

        if token_record.revoked_at is not None:
            self._refresh_tokens.revoke_family(
                token_family_id=token_record.token_family_id,
                revoked_at=now,
            )
            self._db.commit()
            logger.warning(
                "Refresh token reuse detected for family=%s; family revoked.",
                token_record.token_family_id,
            )
            raise AuthenticationError("Refresh token reuse detected. Session revoked.")

        if _ensure_utc(token_record.expires_at) <= now:
            self._refresh_tokens.mark_revoked_if_active(
                token_id=token_record.id,
                revoked_at=now,
            )
            self._db.commit()
            raise AuthenticationError("Refresh token has expired.")

        user: User | None = self._users.get_by_id(token_record.user_id)
        if user is None or not user.is_active:
            self._refresh_tokens.revoke_family(
                token_family_id=token_record.token_family_id,
                revoked_at=now,
            )
            self._db.commit()
            raise AuthenticationError("User account is inactive or unavailable.")

        new_raw_token = generate_refresh_token()
        new_token_hash = hash_refresh_token(new_raw_token)
        new_expires_at = now + timedelta(days=self._settings.REFRESH_TOKEN_EXPIRE_DAYS)

        replacement = self._refresh_tokens.create(
            user_id=user.id,
            token_hash=new_token_hash,
            token_family_id=token_record.token_family_id,
            expires_at=new_expires_at,
        )

        # Atomic conditional revocation guards against concurrent refresh races.
        revoked = self._refresh_tokens.mark_revoked_if_active(
            token_id=token_record.id,
            revoked_at=now,
            replaced_by_token_id=replacement.id,
        )
        if not revoked:
            self._db.rollback()
            self._refresh_tokens.revoke_family(
                token_family_id=token_record.token_family_id,
                revoked_at=now,
            )
            self._db.commit()
            logger.warning(
                "Concurrent refresh race detected for family=%s; family revoked.",
                token_record.token_family_id,
            )
            raise AuthenticationError("Refresh token is no longer valid.")

        self._db.commit()

        access_token = create_access_token(user.id, self._settings)
        token_response = TokenResponse(
            access_token=access_token,
            token_type="bearer",
            expires_in=self._settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        )
        return token_response, new_raw_token

    def logout(self, raw_refresh_token: str | None) -> None:
        """Idempotently revoke only the current refresh token session."""
        if not raw_refresh_token:
            return

        token_hash = hash_refresh_token(raw_refresh_token)
        token_record = self._refresh_tokens.get_by_token_hash(token_hash, for_update=True)
        if token_record is None or token_record.revoked_at is not None:
            return

        self._refresh_tokens.mark_revoked_if_active(
            token_id=token_record.id,
            revoked_at=utc_now(),
        )
        self._db.commit()
