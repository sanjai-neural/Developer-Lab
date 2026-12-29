"""Approval-gated, named HTTPS reads through an explicitly supplied transport."""
import re
from dataclasses import dataclass, field
from typing import Protocol

from agent.core import Tool
from agent.execution import ExecutionDeadlineError
from agent.permissions import PermissionDeniedError, ToolPermission


DEFAULT_MAX_BYTES = 64 * 1024
_MAX_BYTES = 1024 * 1024
_MAX_ENDPOINTS = 64
_ALIAS = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}")
_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_HOST_SUFFIX = re.compile(r"[a-z]{2,63}")
_URL = re.compile(r"https://([a-z0-9.-]{1,253})(/[A-Za-z0-9._~/-]*)")
_TEXT_TYPES = frozenset((
    "text/plain", "text/plain; charset=utf-8",
    "application/json", "application/json; charset=utf-8",
))


class HttpReadError(RuntimeError):
    """A scoped HTTP read failed; no URL or response content is disclosed."""


def _validate_url(url: str) -> None:
    # Deliberately narrow grammar, not a general URL parser or SSRF defense.
    if type(url) is not str or len(url) > 2048:
        raise ValueError("Invalid HTTPS endpoint")
    match = _URL.fullmatch(url)
    if match is None:
        raise ValueError("Invalid HTTPS endpoint")
    host, path = match.groups()
    labels = host.split(".")
    if (len(labels) < 2 or not all(_LABEL.fullmatch(label) for label in labels)
            or not _HOST_SUFFIX.fullmatch(labels[-1])
            or labels[-1] in {"localhost", "local", "internal", "lan", "home"}):
        raise ValueError("Endpoint must use a permitted DNS hostname")
    if "//" in path or any(part in (".", "..") for part in path.split("/")):
        raise ValueError("Endpoint path must be unambiguous")


def _validate_limits(timeout_seconds: float, max_bytes: int) -> None:
    if type(timeout_seconds) not in (int, float) or not 0 < timeout_seconds <= 60:
        raise ValueError("timeout_seconds must be a finite number greater than 0 and at most 60")
    if type(max_bytes) is not int or not 1 <= max_bytes <= _MAX_BYTES:
        raise ValueError("max_bytes must be an integer from 1 to 1048576")


@dataclass(frozen=True)
class HttpEndpoint:
    """A fixed alias and HTTPS URL selected by the trusted host."""

    name: str
    url: str = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.name) is not str or not _ALIAS.fullmatch(self.name):
            raise ValueError("Invalid endpoint alias")
        _validate_url(self.url)


@dataclass(frozen=True)
class HttpGetRequest:
    """A single GET; no caller-controlled headers, body or redirect option."""

    url: str = field(repr=False)
    timeout_seconds: float
    max_bytes: int

    def __post_init__(self) -> None:
        _validate_url(self.url)
        _validate_limits(self.timeout_seconds, self.max_bytes)


@dataclass(frozen=True)
class HttpResponse:
    """Transport result, including the actual response URL and encoding."""

    final_url: str = field(repr=False)
    status: int
    content_type: str
    body: bytes = field(repr=False)
    content_encoding: str = "identity"


class HttpTransport(Protocol):
    """Trusted host adapter. No socket implementation is supplied here.

    Enforce one HTTPS GET to request.url, TLS/peer and egress validation,
    no redirects, credentials, cookies, proxies or retries, bounded reads,
    and a total transport deadline before returning. No decompression.
    A result's final_url must identify the actual response URL.
    """

    def get(self, request: HttpGetRequest) -> HttpResponse: ...


class FixtureHttpTransport:
    """Deterministic, in-memory responses; never opens a network connection."""

    def __init__(self, responses: tuple[HttpResponse, ...]):
        if type(responses) is not tuple or not 1 <= len(responses) <= _MAX_ENDPOINTS:
            raise ValueError("Provide 1 to 64 fixture responses")
        self._responses: dict[str, HttpResponse] = {}
        for response in responses:
            if type(response) is not HttpResponse:
                raise ValueError("Invalid fixture response")
            _validate_url(response.final_url)
            if response.final_url in self._responses:
                raise ValueError("Duplicate fixture URL")
            if type(response.body) is not bytes or len(response.body) > _MAX_BYTES:
                raise ValueError("Invalid fixture body")
            self._responses[response.final_url] = response

    def get(self, request: HttpGetRequest) -> HttpResponse:
        response = self._responses.get(request.url)
        if response is None:
            raise HttpReadError("No matching offline fixture")
        if len(response.body) > request.max_bytes:
            raise HttpReadError("Response exceeds byte limit")
        return response


def _response_text(response: HttpResponse, request: HttpGetRequest) -> str:
    if type(response) is not HttpResponse:
        raise HttpReadError("Invalid transport response")
    if type(response.final_url) is not str or response.final_url != request.url:
        raise HttpReadError("Unexpected response URL")
    if type(response.status) is not int or response.status != 200:
        raise HttpReadError("HTTP response is not successful")
    if (type(response.content_type) is not str or len(response.content_type) > 128
            or response.content_type.lower() not in _TEXT_TYPES):
        raise HttpReadError("Unsupported response content type")
    if type(response.content_encoding) is not str or response.content_encoding not in ("", "identity"):
        raise HttpReadError("Unsupported response encoding")
    if type(response.body) is not bytes or len(response.body) > request.max_bytes:
        raise HttpReadError("Invalid or oversized response body")
    try:
        return response.body.decode("utf-8", errors="strict")
    except UnicodeError:
        raise HttpReadError("Response is not valid UTF-8") from None


def restricted_http_tool(
    endpoints: tuple[HttpEndpoint, ...],
    transport: HttpTransport,
    *,
    timeout_seconds: float = 5.0,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> Tool:
    """Build an opt-in tool from immutable endpoint definitions and a host adapter."""
    if type(endpoints) is not tuple or not 1 <= len(endpoints) <= _MAX_ENDPOINTS:
        raise ValueError("Provide an immutable tuple of 1 to 64 endpoints")
    _validate_limits(timeout_seconds, max_bytes)
    get = getattr(transport, "get", None)
    if not callable(get):
        raise ValueError("An explicit HTTP transport is required")
    allowed: dict[str, HttpGetRequest] = {}
    for endpoint in endpoints:
        if type(endpoint) is not HttpEndpoint or endpoint.name in allowed:
            raise ValueError("Invalid or duplicate endpoint")
        allowed[endpoint.name] = HttpGetRequest(endpoint.url, float(timeout_seconds), max_bytes)

    def execute(name: str) -> str:
        if type(name) is not str or len(name) > 64 or name not in allowed:
            raise PermissionDeniedError("HTTP endpoint is not allowed")
        request = allowed[name]
        try:
            response = get(request)
        except TimeoutError:
            raise ExecutionDeadlineError("HTTP transport timed out") from None
        except PermissionDeniedError:
            raise PermissionDeniedError("HTTP transport denied the request") from None
        except Exception:
            raise HttpReadError("HTTP transport failed") from None
        return _response_text(response, request)

    return Tool("http_get", execute, ToolPermission.APPROVAL_REQUIRED)
