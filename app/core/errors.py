"""Unified API error model and exception handlers."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.status import (
    HTTP_400_BAD_REQUEST,
    HTTP_401_UNAUTHORIZED,
    HTTP_403_FORBIDDEN,
    HTTP_404_NOT_FOUND,
    HTTP_405_METHOD_NOT_ALLOWED,
    HTTP_409_CONFLICT,
    HTTP_413_CONTENT_TOO_LARGE,
    HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    HTTP_422_UNPROCESSABLE_CONTENT,
    HTTP_429_TOO_MANY_REQUESTS,
    HTTP_500_INTERNAL_SERVER_ERROR,
    HTTP_503_SERVICE_UNAVAILABLE,
)

from app.core.logging import get_logger

logger = get_logger(__name__)


class AppError(Exception):
    """Domain error rendered as a unified JSON envelope."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = HTTP_400_BAD_REQUEST,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details or {}


class UnauthorizedError(AppError):
    def __init__(self, message: str = "Authentication required") -> None:
        super().__init__("UNAUTHORIZED", message, HTTP_401_UNAUTHORIZED)


class ForbiddenError(AppError):
    def __init__(self, message: str = "Access denied") -> None:
        super().__init__("FORBIDDEN", message, HTTP_403_FORBIDDEN)


class NotFoundError(AppError):
    def __init__(self, message: str = "Resource not found") -> None:
        super().__init__("NOT_FOUND", message, HTTP_404_NOT_FOUND)


class QuotaExceededError(AppError):
    def __init__(self, message: str = "Daily token quota exceeded") -> None:
        super().__init__("QUOTA_EXCEEDED", message, HTTP_429_TOO_MANY_REQUESTS)


class RateLimitedError(AppError):
    def __init__(self, message: str = "Too many requests") -> None:
        super().__init__("RATE_LIMITED", message, HTTP_429_TOO_MANY_REQUESTS)


class UpstreamUnavailableError(AppError):
    def __init__(self, message: str = "Upstream service unavailable") -> None:
        super().__init__("UPSTREAM_UNAVAILABLE", message, HTTP_503_SERVICE_UNAVAILABLE)


class PayloadTooLargeError(AppError):
    def __init__(self, message: str = "Uploaded file is too large") -> None:
        super().__init__("PAYLOAD_TOO_LARGE", message, HTTP_413_CONTENT_TOO_LARGE)


class UnsupportedMediaTypeError(AppError):
    def __init__(self, message: str = "Unsupported file type") -> None:
        super().__init__("UNSUPPORTED_MEDIA_TYPE", message, HTTP_415_UNSUPPORTED_MEDIA_TYPE)


class ValidationFailedError(AppError):
    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            "VALIDATION_ERROR",
            message,
            HTTP_422_UNPROCESSABLE_CONTENT,
            details,
        )


def _trace_id(request: Request) -> str:
    return str(getattr(request.state, "trace_id", ""))


def _envelope(
    code: str,
    message: str,
    trace_id: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "error": {
            "code": code,
            "message": message,
            "trace_id": trace_id,
            "details": details or {},
        }
    }


def register_exception_handlers(app: FastAPI) -> None:
    """Register handlers that always return the unified envelope."""

    @app.exception_handler(AppError)
    async def _app_error(request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_envelope(exc.code, exc.message, _trace_id(request), exc.details),
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code_by_status = {
            HTTP_400_BAD_REQUEST: "BAD_REQUEST",
            HTTP_401_UNAUTHORIZED: "UNAUTHORIZED",
            HTTP_403_FORBIDDEN: "FORBIDDEN",
            HTTP_404_NOT_FOUND: "NOT_FOUND",
            HTTP_405_METHOD_NOT_ALLOWED: "METHOD_NOT_ALLOWED",
            HTTP_409_CONFLICT: "CONFLICT",
            HTTP_422_UNPROCESSABLE_CONTENT: "VALIDATION_ERROR",
            HTTP_429_TOO_MANY_REQUESTS: "RATE_LIMITED",
            HTTP_503_SERVICE_UNAVAILABLE: "UPSTREAM_UNAVAILABLE",
        }
        code = code_by_status.get(exc.status_code, "INTERNAL_ERROR")
        return JSONResponse(
            status_code=exc.status_code,
            content=_envelope(code, str(exc.detail), _trace_id(request)),
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=HTTP_422_UNPROCESSABLE_CONTENT,
            content=_envelope(
                "VALIDATION_ERROR",
                "Request validation failed",
                _trace_id(request),
                {
                    # Do not echo raw input back: it may contain PII.
                    "errors": jsonable_encoder(
                        [
                            {
                                "loc": error.get("loc"),
                                "msg": error.get("msg"),
                                "type": error.get("type"),
                            }
                            for error in exc.errors()
                        ]
                    )
                },
            ),
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled_exception", extra={"path": request.url.path})
        return JSONResponse(
            status_code=HTTP_500_INTERNAL_SERVER_ERROR,
            content=_envelope("INTERNAL_ERROR", "Internal server error", _trace_id(request)),
        )
