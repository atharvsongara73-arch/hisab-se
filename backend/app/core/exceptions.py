"""Domain exceptions and unified HTTP error response helpers."""

from typing import Any


class AppError(Exception):
    """Base application exception mapped to a consistent JSON error envelope."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
        details: Any | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details


class NotFoundError(AppError):
    """Raised when a requested resource does not exist."""

    def __init__(self, code: str, message: str, details: Any | None = None) -> None:
        super().__init__(code=code, message=message, status_code=404, details=details)


class ValidationDomainError(AppError):
    """Raised when business-rule validation fails."""

    def __init__(self, code: str, message: str, details: Any | None = None) -> None:
        super().__init__(code=code, message=message, status_code=422, details=details)


class OptimizationInfeasibleError(AppError):
    """Raised when the OR-Tools solver cannot satisfy hard campaign constraints."""

    def __init__(self, message: str, details: Any | None = None) -> None:
        super().__init__(
            code="OPTIMIZATION_INFEASIBLE",
            message=message,
            status_code=422,
            details=details,
        )


class ModelUnavailableError(AppError):
    """Raised when trained ML artifacts are missing or cannot be loaded."""

    def __init__(self, message: str, details: Any | None = None) -> None:
        super().__init__(
            code="MODEL_UNAVAILABLE",
            message=message,
            status_code=503,
            details=details,
        )


class ServiceUnavailableError(AppError):
    """Raised when a critical dependency such as PostgreSQL is unavailable."""

    def __init__(self, code: str, message: str, details: Any | None = None) -> None:
        super().__init__(code=code, message=message, status_code=503, details=details)


def format_error_payload(
    *,
    code: str,
    message: str,
    request_id: str | None = None,
    details: Any | None = None,
) -> dict[str, Any]:
    """Build the standardized JSON error envelope documented in API_CONTRACT.md."""
    return {
        "error": {
            "code": code,
            "message": message,
            "details": details,
            "request_id": request_id,
        }
    }
