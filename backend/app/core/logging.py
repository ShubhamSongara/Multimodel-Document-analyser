"""Centralized application logging configuration."""

import logging
import re
import sys

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S%z"

_SENSITIVE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)\S+"),
    re.compile(r"(?i)(password|passwd|pwd|secret|token|api_key)\s*[:=]\s*\S+"),
    re.compile(r"(postgresql(?:\+\w+)?://[^:\s]+:)[^@\s]+(@)"),
)


class SensitiveDataFilter(logging.Filter):
    """Defense-in-depth filter that redacts accidental secret patterns from log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            sanitized = record.msg
            sanitized = _SENSITIVE_PATTERNS[0].sub(r"\1[REDACTED]", sanitized)
            sanitized = _SENSITIVE_PATTERNS[1].sub(r"\1=[REDACTED]", sanitized)
            sanitized = _SENSITIVE_PATTERNS[2].sub(r"\1[REDACTED]\2", sanitized)
            record.msg = sanitized
        return True


def configure_logging(log_level: str = "INFO") -> None:
    """Configure application logging without duplicate handlers or propagation loops."""
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
    sensitive_filter = SensitiveDataFilter()

    app_logger = logging.getLogger("app")
    app_logger.setLevel(numeric_level)
    app_logger.propagate = False
    app_logger.handlers.clear()

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(numeric_level)
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(sensitive_filter)
    app_logger.addHandler(stream_handler)

    for uvicorn_logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uv_logger = logging.getLogger(uvicorn_logger_name)
        uv_logger.setLevel(numeric_level)


def get_logger(name: str) -> logging.Logger:
    """Return a logger namespaced under the application logger."""
    if name.startswith("app.") or name == "app":
        return logging.getLogger(name)
    return logging.getLogger(f"app.{name}")
