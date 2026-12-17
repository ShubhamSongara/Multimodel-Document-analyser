"""Unit tests for Pydantic application settings."""

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def _valid_env() -> dict[str, str]:
    return {
        "APP_NAME": "Test App",
        "APP_ENV": "test",
        "DEBUG": "true",
        "API_V1_PREFIX": "/api/v1/",
        "API_VERSION": "0.1.0",
        "DATABASE_URL": "postgresql+psycopg://user:pass@localhost:5432/document_rag",
        "JWT_SECRET_KEY": "a-very-secure-test-secret-key-12345",
        "FRONTEND_ORIGINS": "http://localhost:5173, https://app.example.com/",
        "LOG_LEVEL": "debug",
    }


def test_settings_load_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings should parse, normalize, and validate environment variables."""
    for key, value in _valid_env().items():
        monkeypatch.setenv(key, value)

    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.APP_NAME == "Test App"
    assert settings.APP_ENV == "test"
    assert settings.DEBUG is True
    assert settings.API_V1_PREFIX == "/api/v1"
    assert settings.FRONTEND_ORIGINS == ["http://localhost:5173", "https://app.example.com"]
    assert settings.LOG_LEVEL == "DEBUG"
    assert settings.JWT_SECRET_KEY.get_secret_value() == "a-very-secure-test-secret-key-12345"


def test_settings_missing_critical_config_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing DATABASE_URL or JWT_SECRET_KEY must raise ValidationError."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("DATABASE_URL", "sqlite:///./local.db"),
        ("DATABASE_URL", "postgresql+psycopg://localhost"),
        ("JWT_SECRET_KEY", "too-short"),
        ("API_V1_PREFIX", "api/v1"),
        ("FRONTEND_ORIGINS", "ftp://invalid-origin.com"),
        ("FRONTEND_ORIGINS", "http://localhost:5173/some-path"),
    ],
)
def test_settings_invalid_values_raise(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    bad_value: str,
) -> None:
    """Invalid configuration values must fail validation."""
    env = _valid_env()
    env[field] = bad_value
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]
