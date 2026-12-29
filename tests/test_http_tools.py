import json
import unittest
from dataclasses import FrozenInstanceError, replace
from unittest.mock import patch

from agent.core import Action, Finish, Status, ToolRegistry, run_agent
from agent.execution import ExecutionDeadlineError, ExecutionPolicy, TransientToolError
from agent.http_tools import (
    FixtureHttpTransport, HttpEndpoint, HttpGetRequest, HttpReadError,
    HttpResponse, restricted_http_tool,
)
from agent.models import ModelPlanner, ScriptedModel
from agent.permissions import ApprovalRequest, ApprovalRequiredError, PermissionDeniedError, ToolPermission
from agent.planner import local_registry
from agent.planning import SequentialPlanner


URL = "https://reports.example.invalid/daily.txt"
OTHER = "https://reports.example.invalid/summary.json"
ENDPOINT = HttpEndpoint("daily", URL)
RESPONSE = HttpResponse(URL, 200, "text/plain; charset=utf-8", "hello உலகம்\n".encode())


class RecordingTransport:
    def __init__(self, response=RESPONSE, error=None):
        self.response = response
        self.error = error
        self.requests = []

    def get(self, request):
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return self.response


class ConfigurationTests(unittest.TestCase):
    def test_default_registry_has_no_http_access(self):
        self.assertNotIn("http_get", local_registry().names)

    def test_alias_rejects_invalid_values(self):
        for name in ("", "a b", "1start", "a/b", "a\n", "a" * 65, None):
            with self.subTest(name=name), self.assertRaises(ValueError):
                HttpEndpoint(name, URL)

    def test_unsafe_and_ambiguous_urls_are_rejected(self):
        urls = (
            "http://reports.example.invalid/daily.txt", "HTTPS://reports.example.invalid/daily.txt",
            "https://reports.example.invalid", "https://reports.example.invalid:443/daily.txt",
            "https://name@reports.example.invalid/daily.txt", "https://name:pw@reports.example.invalid/daily.txt",
            "https://reports.example.invalid/daily.txt?token=x", "https://reports.example.invalid/a#b",
            "https://reports.example.invalid/a/%2e%2e/b", "https://reports.example.invalid/../b",
            "https://reports.example.invalid/./b", "https://reports.example.invalid//b",
            "https://reports.example.invalid/a\\b", "https://reports.example.invalid/a\n",
            "https://reports.example.invalid/a b", "https://reports.example.invalid/a\x00",
            "https://localhost/a", "https://server.local/a", "https://server.internal/a",
            "https://127.0.0.1/a", "https://127.1/a", "https://0x7f.0x1/a",
            "https://[::1]/a", "https://reports.example.invalid./a", "https://-host.com/a",
            "https://a..com/a", "https://a" + "b" * 63 + ".com/a", "https://host.com/" + "x" * 2048,
            "https://host.com/é", None,
        )
        for url in urls:
            with self.subTest(url=url), self.assertRaises(ValueError):
                HttpEndpoint("daily", url)

    def test_canonical_fixed_https_paths_are_accepted(self):
        for url in ("https://example.invalid/", URL, OTHER, "https://api-v2.example.invalid/v1/a_b-1.~"):
            with self.subTest(url=url):
                self.assertEqual(HttpEndpoint("daily", url).url, url)

    def test_invalid_configuration_never_dispatches(self):
        transport = RecordingTransport()
        for endpoints in ((), [ENDPOINT], (ENDPOINT, ENDPOINT), ("daily",),
                          tuple(HttpEndpoint(f"e{i}", URL) for i in range(65))):
            with self.subTest(endpoints=endpoints), self.assertRaises(ValueError):
                restricted_http_tool(endpoints, transport)
        for timeout in (True, 0, -1, 61, float("nan"), float("inf"), "5"):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                restricted_http_tool((ENDPOINT,), transport, timeout_seconds=timeout)
            with self.assertRaises(ValueError):
                HttpGetRequest(URL, timeout, 10)
        for cap in (True, 0, -1, 1.5, 1048577, "10"):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                restricted_http_tool((ENDPOINT,), transport, max_bytes=cap)
            with self.assertRaises(ValueError):
                HttpGetRequest(URL, 1, cap)
        for invalid in (None, object()):
            with self.assertRaises(ValueError):
                restricted_http_tool((ENDPOINT,), invalid)
        self.assertEqual(transport.requests, [])

    def test_request_and_endpoint_are_immutable_and_hide_url_in_repr(self):
        request = HttpGetRequest(URL, 5, 12)
        for instance in (ENDPOINT, request):
            with self.assertRaises(FrozenInstanceError):
                instance.url = OTHER
            self.assertNotIn(URL, repr(instance))
        self.assertNotIn(URL, repr(RESPONSE))
        self.assertNotIn("hello", repr(RESPONSE))


class HttpToolTests(unittest.TestCase):
    def setUp(self):
        self.transport = RecordingTransport()
        self.tool = restricted_http_tool((ENDPOINT,), self.transport, timeout_seconds=3, max_bytes=128)
        self.registry = ToolRegistry((self.tool,), approval=lambda request: True)
        self.action = Action("http_get", "daily")

    def test_exact_named_request_has_only_fixed_url_and_limits(self):
        self.assertEqual(self.registry.call(self.action), "hello உலகம்\n")
        self.assertEqual(self.transport.requests, [HttpGetRequest(URL, 3, 128)])
        self.assertEqual(set(vars(self.transport.requests[0])), {"url", "timeout_seconds", "max_bytes"})
        self.assertIs(self.tool.permission, ToolPermission.APPROVAL_REQUIRED)
        self.assertFalse(self.tool.retry_safe)

    def test_named_endpoints_are_selected_without_url_construction(self):
        other = HttpEndpoint("summary", OTHER)
        self.transport.response = HttpResponse(OTHER, 200, "application/json", b'{"count": 3}')
        registry = ToolRegistry((restricted_http_tool((ENDPOINT, other), self.transport),),
                                approval=lambda request: True)
        self.assertEqual(registry.call(Action("http_get", "summary")), '{"count": 3}')
        self.assertEqual(self.transport.requests, [HttpGetRequest(OTHER, 5, 65536)])

    def test_no_approval_and_declined_approval_do_not_call_transport(self):
        with self.assertRaises(ApprovalRequiredError):
            ToolRegistry((self.tool,)).call(self.action)
        for value in (False, "yes", 1):
            with self.subTest(value=value), self.assertRaises(PermissionDeniedError):
                ToolRegistry((self.tool,), approval=lambda request: value).call(self.action)
        self.assertEqual(self.transport.requests, [])

    def test_exact_approval_every_time(self):
        requests = []

        def approve(request):
            requests.append(request)
            return len(requests) == 1

        registry = ToolRegistry((self.tool,), approval=approve)
        registry.call(self.action)
        with self.assertRaises(PermissionDeniedError):
            registry.call(self.action)
        self.assertEqual(requests, [ApprovalRequest("http_get", "daily")] * 2)
        self.assertEqual(len(self.transport.requests), 1)

    def test_unlisted_names_urls_and_dynamic_parameters_never_dispatch(self):
        for name in (URL, OTHER, "DAILY", " daily", "daily\n", "daily?x=secret",
                     "daily/../summary", "daily#x", "unknown", "", "a" * 65):
            with self.subTest(name=name), self.assertRaises(PermissionDeniedError):
                self.registry.call(Action("http_get", name))
        self.assertEqual(self.transport.requests, [])

    def test_response_requires_exact_url_and_success_status(self):
        for response in (replace(RESPONSE, final_url=OTHER), replace(RESPONSE, final_url=None),
                         replace(RESPONSE, status=301), replace(RESPONSE, status=204),
                         replace(RESPONSE, status=403), replace(RESPONSE, status=500),
                         replace(RESPONSE, status="200"), replace(RESPONSE, status=True)):
            with self.subTest(response=response), self.assertRaises(HttpReadError):
                self.transport.response = response
                self.registry.call(self.action)

    def test_response_rejects_nontext_encoding_and_compression(self):
        for response in (replace(RESPONSE, content_type="text/html"),
                         replace(RESPONSE, content_type="application/octet-stream"),
                         replace(RESPONSE, content_type="text/plain; charset=latin-1"),
                         replace(RESPONSE, content_type=None),
                         replace(RESPONSE, content_encoding="gzip"),
                         replace(RESPONSE, content_encoding="br"),
                         replace(RESPONSE, content_encoding=None),
                         replace(RESPONSE, body=b"\xff"),
                         replace(RESPONSE, body=bytearray(b"hi")),
                         replace(RESPONSE, body="hi"), None):
            with self.subTest(response=response), self.assertRaises(HttpReadError):
                self.transport.response = response
                self.registry.call(self.action)

    def test_content_type_variants_and_empty_body(self):
        for content_type in ("text/plain", "Text/Plain; Charset=UTF-8", "application/json",
                             "application/json; charset=utf-8"):
            with self.subTest(content_type=content_type):
                self.transport.response = HttpResponse(URL, 200, content_type, b"", "")
                self.assertEqual(self.registry.call(self.action), "")

    def test_size_cap_uses_bytes_and_never_returns_truncated_text(self):
        tool = restricted_http_tool((ENDPOINT,), self.transport, max_bytes=2)
        registry = ToolRegistry((tool,), approval=lambda request: True)
        self.transport.response = replace(RESPONSE, body="é".encode())
        self.assertEqual(registry.call(self.action), "é")
        self.transport.response = replace(RESPONSE, body="éx".encode())
        with self.assertRaises(HttpReadError):
            registry.call(self.action)
        self.assertEqual(self.transport.requests[-1].max_bytes, 2)

    def test_transport_errors_are_sanitized_and_never_retried(self):
        for error, expected in ((RuntimeError("secret transport detail"), Status.FAILED),
                                (TransientToolError("secret transient detail"), Status.FAILED),
                                (TimeoutError("secret timeout detail"), Status.TIMED_OUT),
                                (PermissionDeniedError("secret denied detail"), Status.PERMISSION_DENIED)):
            with self.subTest(error=type(error)):
                transport = RecordingTransport(error=error)
                registry = ToolRegistry((restricted_http_tool((ENDPOINT,), transport),), approval=lambda request: True)
                result = run_agent("read report", "", lambda state: self.action,
                                   registry, policy=ExecutionPolicy(max_attempts=3))
                self.assertIs(result.status, expected)
                self.assertEqual(result.state.observations, ())
                self.assertIsNone(result.output)
                self.assertNotIn("secret", result.error)
                self.assertEqual(len(transport.requests), 1)

    def test_direct_error_messages_do_not_expose_transport_details(self):
        for error, expected in ((RuntimeError("secret URL"), HttpReadError),
                                (TimeoutError("secret URL"), ExecutionDeadlineError),
                                (PermissionDeniedError("secret URL"), PermissionDeniedError)):
            self.transport.error = error
            with self.subTest(error=type(error)), self.assertRaises(expected) as caught:
                self.registry.call(self.action)
            self.assertNotIn("secret", str(caught.exception))

    def test_late_approval_never_dispatches_and_late_response_is_discarded(self):
        now = [0.0]

        def approve(request):
            now[0] = 2.0
            return True

        registry = ToolRegistry((self.tool,), approval=approve)
        result = run_agent("report", "", lambda state: self.action, registry,
                           clock=lambda: now[0], policy=ExecutionPolicy(10, 1))
        self.assertIs(result.status, Status.TIMED_OUT)
        self.assertEqual(self.transport.requests, [])
        now[0] = 0.0
        original = self.transport.get

        def late(request):
            now[0] = 2.0
            return original(request)

        with patch.object(self.transport, "get", side_effect=late):
            tool = restricted_http_tool((ENDPOINT,), self.transport)
            result = run_agent("report", "", lambda state: self.action,
                               ToolRegistry((tool,), approval=lambda request: True),
                               clock=lambda: now[0], policy=ExecutionPolicy(10, 1))
        self.assertIs(result.status, Status.TIMED_OUT)
        self.assertEqual(result.state.observations, ())
        self.assertEqual(len(self.transport.requests), 1)

    def test_model_path_cannot_bypass_permission_or_allowlist(self):
        for name, approve, expected in (
            ("daily", None, Status.APPROVAL_REQUIRED),
            (URL, lambda request: True, Status.PERMISSION_DENIED),
            ("daily", lambda request: True, Status.COMPLETED),
        ):
            with self.subTest(name=name, status=expected):
                registry = ToolRegistry((self.tool,), approval=approve)
                model = ScriptedModel((
                    json.dumps({"type": "action", "tool": "http_get", "text": name}),
                    json.dumps({"type": "finish", "output": "done"}),
                ))
                result = run_agent("report", "", ModelPlanner(model, registry), registry)
                self.assertIs(result.status, expected)
                if expected is Status.COMPLETED:
                    self.assertEqual(result.state.observations[0].output, "hello உலகம்\n")
                else:
                    self.assertEqual(result.state.observations, ())
        self.assertEqual(len(self.transport.requests), 1)


class FixtureTransportTests(unittest.TestCase):
    def test_fixture_can_complete_agent_plan_without_sockets(self):
        transport = FixtureHttpTransport((RESPONSE,))
        registry = ToolRegistry((restricted_http_tool((ENDPOINT,), transport),),
                                approval=lambda request: request == ApprovalRequest("http_get", "daily"))
        planner = SequentialPlanner("report", ("http_get",), registry)
        with patch("socket.create_connection", side_effect=AssertionError("Unexpected socket")), \
                patch("socket.socket", side_effect=AssertionError("Unexpected socket")):
            result = run_agent("report", "daily", planner, registry, max_steps=2)
        self.assertIs(result.status, Status.COMPLETED)
        self.assertEqual(result.output, "hello உலகம்\n")

    def test_fixture_has_no_fallback_and_enforces_requested_cap(self):
        transport = FixtureHttpTransport((RESPONSE,))
        for request in (HttpGetRequest(OTHER, 1, 100), HttpGetRequest(URL, 1, 1)):
            with self.subTest(request=request), self.assertRaises(HttpReadError):
                transport.get(request)

    def test_fixture_configuration_rejects_duplicates_and_invalid_bodies(self):
        for responses in ((), [RESPONSE], (RESPONSE, RESPONSE), ("invalid",),
                          (replace(RESPONSE, body="invalid"),),
                          (replace(RESPONSE, body=b"x" * 1048577),)):
            with self.subTest(kind=type(responses)), self.assertRaises(ValueError):
                FixtureHttpTransport(responses)


if __name__ == "__main__":
    unittest.main()
