"""The dashboard's only way to reach data: a small client for the CardioTwin AI REST API.

No Streamlit here, so it can be tested on its own. Every failure becomes an ApiError with a message
written for the person using the dashboard; the API key is never part of a message.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import httpx

START_HINT = r"Start it from the project folder: .\.venv\Scripts\python.exe -m uvicorn api.main:app --port 8000"


@dataclass
class ApiError(Exception):
    """A request that did not succeed. `status` is None when the API could not be reached."""

    message: str
    status: int | None = None
    code: str = "error"
    request_id: str | None = None
    details: list[dict[str, Any]] = field(default_factory=list)

    def __str__(self) -> str:
        return self.message

    @property
    def title(self) -> str:
        return {
            None: "The API is not reachable",
            401: "The API refused the key",
            404: "Not found",
            409: "Not possible for this record",
            413: "File too large",
            422: "The input was not accepted",
            503: "The API is not ready",
        }.get(self.status, "The request failed" if (self.status or 0) < 500 else "Server error")


class ApiClient:
    """GET/POST/PATCH against the API with the X-API-Key header. Raises ApiError on any failure."""

    def __init__(self, base_url: str, api_key: str, timeout: float = 60, http: httpx.Client | None = None):
        self.base_url = base_url.rstrip("/")
        self._key = api_key
        self._http = http or httpx.Client(base_url=self.base_url, timeout=timeout)

    def __repr__(self) -> str:  # never show the key
        return f"ApiClient({self.base_url!r})"

    def get(self, path: str, **params: Any) -> Any:
        return self.request("GET", path, params={k: v for k, v in params.items() if v is not None})

    def post(self, path: str, json: Any = None, *, params: dict | None = None, files: Any = None,
             data: dict | None = None) -> Any:
        return self.request("POST", path, params=params, json=json, files=files, data=data)

    def patch(self, path: str, json: Any) -> Any:
        return self.request("PATCH", path, json=json)

    def get_bytes(self, path: str) -> bytes:
        return self.request("GET", path, raw=True)

    def request(self, method: str, path: str, *, raw: bool = False, **kwargs: Any) -> Any:
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        try:
            response = self._http.request(method, path, headers={"X-API-Key": self._key}, **kwargs)
        except httpx.TimeoutException:
            raise ApiError(f"The API at {self.base_url} did not answer in time. Try again; "
                           "ECG analysis and agent questions can take a few seconds.", code="timeout") from None
        except httpx.HTTPError:
            raise ApiError(f"Nothing answered at {self.base_url}. {START_HINT}", code="api_unreachable") from None
        if response.is_success:
            return response.content if raw else response.json()
        raise self._error(response)

    @staticmethod
    def _error(response: httpx.Response) -> ApiError:
        try:
            body = response.json().get("error", {})
        except (ValueError, AttributeError):
            body = {}
        request_id = body.get("request_id") or response.headers.get("X-Request-ID")
        status = response.status_code
        if status == 401:
            message = "API_KEY in .env does not match the key the API was started with. Restart both after changing it."
        elif status == 503 and body.get("code") == "unavailable":
            message = "The API has no key set: put API_KEY in .env and restart the API."
        elif status >= 500:
            message = "Something went wrong on the server. Its log has the details under the request id below."
        else:
            message = body.get("message") or f"HTTP {status}"
        details = body.get("details") or []
        return ApiError(message, status=status, code=body.get("code", "http_error"), request_id=request_id,
                        details=details)
