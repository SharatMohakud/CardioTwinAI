"""Error responses, request ids and request logging.

Every error has the same shape and never contains a stack trace:

    {"error": {"code": "not_found", "message": "...", "request_id": "3f2c9a1b7e4d", "details": [...]}}
"""
from __future__ import annotations

import logging
import re
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from agents.monitoring_agent.rules import ConfigError
from digital_twin.simulator import ScenarioError
from digital_twin.state import NoMeasurementsError, TwinError
from models.cardiac_risk.predict import ModelNotTrainedError, RiskInputError
from models.ecg.predict import EcgInputError

logger = logging.getLogger("cardiotwin.api")
REQUEST_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class NotFoundError(LookupError):
    """A record other than a patient was not found."""


class ConflictError(RuntimeError):
    """The request is valid but cannot be done in the current state (e.g. a read-only dataset row)."""


class InvalidInputError(ValueError):
    """Input that passes the schema but is still not usable (e.g. a bad ECG file)."""


def error_body(request: Request, status: int, code: str, message: str, details=None) -> JSONResponse:
    body = {"code": code, "message": message, "request_id": getattr(request.state, "request_id", None)}
    if details is not None:
        body["details"] = details
    return JSONResponse({"error": body}, status_code=status)


def _validation_details(exc: RequestValidationError) -> list[dict]:
    return [{"location": ".".join(str(part) for part in error["loc"]), "message": error["msg"]}
            for error in exc.errors()]


def install(app: FastAPI) -> None:
    @app.middleware("http")
    async def request_context(request: Request, call_next):
        given = request.headers.get("X-Request-ID", "")
        request.state.request_id = given if REQUEST_ID.match(given) else uuid.uuid4().hex[:12]
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:  # a crash outside the routes: still logged with the request id
            logger.exception("unhandled error, request %s", request.state.request_id)
            response = error_body(request, 500, "internal_error", "Internal server error. Quote the request id.")
        ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request.state.request_id
        logger.info("request_id=%s method=%s path=%s status=%s ms=%.1f", request.state.request_id,
                    request.method, request.url.path, response.status_code, ms)
        return response

    handlers = [
        (NoMeasurementsError, 409, "no_measurements"),
        (TwinError, 404, "not_found"),
        (NotFoundError, 404, "not_found"),
        (ConflictError, 409, "conflict"),
        (ScenarioError, 422, "invalid_scenario"),
        (RiskInputError, 422, "invalid_features"),
        (InvalidInputError, 422, "invalid_input"),
        (EcgInputError, 422, "invalid_ecg"),
        (ModelNotTrainedError, 503, "model_not_trained"),
        (ConfigError, 500, "configuration_error"),
    ]
    for exception, status, code in handlers:
        def handle(request: Request, exc: Exception, status=status, code=code) -> JSONResponse:
            return error_body(request, status, code, str(exc))

        app.add_exception_handler(exception, handle)

    @app.exception_handler(RequestValidationError)
    async def validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        return error_body(request, 422, "validation_error", "The request is not valid.", _validation_details(exc))

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        codes = {401: "unauthorized", 403: "forbidden", 404: "not_found", 405: "method_not_allowed",
                 413: "too_large", 503: "unavailable"}
        response = error_body(request, exc.status_code, codes.get(exc.status_code, "http_error"), str(exc.detail))
        for name, value in (exc.headers or {}).items():
            response.headers[name] = value
        return response

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled error, request %s", getattr(request.state, "request_id", None))
        return error_body(request, 500, "internal_error", "Internal server error. Quote the request id.")
