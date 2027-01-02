"""Phase 11 analytical engine domain exceptions."""

from fastapi import status

from app.core.exceptions import AppException


class AnalyticsValidationError(AppException):
    """Raised when an analytical request, column, type, or plan is invalid."""

    def __init__(self, message: str, *, error_code: str = "ANALYTICS_VALIDATION_ERROR") -> None:
        super().__init__(
            message,
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code=error_code,
        )


class AnalyticsExecutionError(AppException):
    """Raised when analytical execution fails due to data, limits, or timeout."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = status.HTTP_422_UNPROCESSABLE_CONTENT,
        error_code: str = "ANALYTICS_EXECUTION_ERROR",
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            error_code=error_code,
        )
