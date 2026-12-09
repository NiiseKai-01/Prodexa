"""
Global exception handlers.

Translates our custom exception hierarchy (app/core/exceptions.py) into
consistent JSON error responses, so route handlers never need
try/except blocks just to convert a domain error into an HTTP response.
"""
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.exceptions import ProdexaAppException
from app.core.logging import get_logger

logger = get_logger("api.exception_handlers")


def register_exception_handlers(app: FastAPI) -> None:
    """Attach all global exception handlers to the FastAPI app instance."""

    @app.exception_handler(ProdexaAppException)
    async def handle_prodexa_app_exception(request: Request, exc: ProdexaAppException) -> JSONResponse:
        logger.warning(
            "handled_application_exception",
            path=str(request.url.path),
            error_type=type(exc).__name__,
            message=exc.message,
            status_code=exc.status_code,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": type(exc).__name__,
                "detail": exc.message,
                "status_code": exc.status_code,
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_exception(request: Request, exc: Exception) -> JSONResponse:
        # Catch-all for anything not already a ProdexaAppException (e.g. a
        # bug, a third-party library raising something unexpected). Logs
        # the full exception server-side but never leaks internals to
        # the client.
        logger.error(
            "unhandled_exception",
            path=str(request.url.path),
            error_type=type(exc).__name__,
            error=str(exc),
            exc_info=True,
        )
        return JSONResponse(
            status_code=500,
            content={
                "error": "InternalServerError",
                "detail": "An unexpected error occurred. Please try again or contact support.",
                "status_code": 500,
            },
        )
