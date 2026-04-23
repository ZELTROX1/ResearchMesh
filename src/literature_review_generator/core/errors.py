"""
Structured error types and helpers.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from .models import ErrorCategory, ErrorResponse


class LiteratureReviewError(Exception):
    """Structured exception used across the application."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str,
        category: ErrorCategory,
        http_status: int,
        stage: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        retryable: bool = False,
        original_error: Optional[BaseException] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.category = category
        self.http_status = http_status
        self.stage = stage
        self.details = details or {}
        self.retryable = retryable
        self.original_error = original_error

    def to_response(self) -> ErrorResponse:
        """Convert the exception into a structured response payload."""
        return ErrorResponse(
            error_code=self.error_code,
            category=self.category,
            message=self.message,
            stage=self.stage,
            details=self.details,
            retryable=self.retryable,
        )


def ensure_structured_error(
    exc: BaseException,
    *,
    error_code: str = "INTERNAL_ERROR",
    category: ErrorCategory = ErrorCategory.SYSTEM,
    http_status: int = 500,
    stage: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
    retryable: bool = False,
) -> LiteratureReviewError:
    """Normalize arbitrary exceptions into LiteratureReviewError."""
    if isinstance(exc, LiteratureReviewError):
        return exc

    merged_details = details.copy() if details else {}
    merged_details.setdefault("exception_type", exc.__class__.__name__)

    return LiteratureReviewError(
        str(exc),
        error_code=error_code,
        category=category,
        http_status=http_status,
        stage=stage,
        details=merged_details,
        retryable=retryable,
        original_error=exc,
    )
