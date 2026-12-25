"""Integration tests for Alembic configuration and baseline migration execution."""

from pathlib import Path

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, text

from alembic import command
from app.core.config import get_settings

BACKEND_DIR = Path(__file__).resolve().parents[2]
ALEMBIC_INI_PATH = BACKEND_DIR / "alembic.ini"


def test_alembic_ini_has_no_hardcoded_credentials() -> None:
    """alembic.ini must not contain a hardcoded database URL or password."""
    cfg = Config(str(ALEMBIC_INI_PATH))
    assert not cfg.get_main_option("sqlalchemy.url")

    script_dir = ScriptDirectory.from_config(cfg)
    assert script_dir.get_current_head() == "f01170c10726"


def test_alembic_upgrade_and_revision_tracking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Alembic should apply the baseline migration and record it in alembic_version."""
    db_file = tmp_path / "alembic_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    # Configure Settings-compatible env (bypassing PostgreSQL validator only for isolated
    # Alembic runner test by monkeypatching get_settings in alembic/env.py).
    class _StubSettings:
        DATABASE_URL = db_url

    monkeypatch.setattr("app.core.config.get_settings", lambda: _StubSettings())
    get_settings.cache_clear()

    cfg = Config(str(ALEMBIC_INI_PATH))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))

    command.upgrade(cfg, "head")

    engine = create_engine(db_url)
    try:
        with engine.connect() as conn:
            version = conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
            assert version == "f01170c10726"
            tables = {
                row[0]
                for row in conn.execute(
                    text("SELECT name FROM sqlite_master WHERE type='table'")
                ).fetchall()
            }
            assert {
                "users",
                "refresh_tokens",
                "workspaces",
                "documents",
                "chats",
                "messages",
                "document_chunks",
                "alembic_version",
            }.issubset(tables)
    finally:
        engine.dispose()
        get_settings.cache_clear()
