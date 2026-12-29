# Milestone 12 — Restricted HTTP read capability

An agent often needs a small, known report from an approved service.
Instead of giving the planner a general HTTP client, the host registers fixed
endpoint aliases. A proposed action can select an alias but cannot construct a
URL, append parameters, select a method, or send an arbitrary payload.

This milestone implements the approval, request and response boundary and
an offline transport. **No live HTTP transport is shipped or enabled.** The
default CLI still uses only its local offline tools.

## Offline operational report

Run this example from the repository root. The reserved `.invalid` hostname
is a fixture identifier only; no DNS or network call is made. The callback is
a deterministic approval test double, not a human approval interface.

```python
import json

from agent.core import Status, Tool, ToolRegistry, run_agent
from agent.http_tools import (
    FixtureHttpTransport, HttpEndpoint, HttpResponse, restricted_http_tool,
)
from agent.permissions import ApprovalRequest, ToolPermission
from agent.planning import SequentialPlanner

endpoint = HttpEndpoint("daily-report", "https://reports.example.invalid/daily.json")
transport = FixtureHttpTransport((
    HttpResponse(endpoint.url, 200, "application/json", b'{"open_tasks": 3}'),
))
reader = restricted_http_tool((endpoint,), transport, timeout_seconds=3)

def fixture_approval(request):
    return request == ApprovalRequest("http_get", "daily-report")

registry = ToolRegistry((
    reader,
    Tool("extract_open_tasks", lambda text: str(json.loads(text)["open_tasks"]),
         ToolPermission.READ_ONLY),
), approval=fixture_approval)
planner = SequentialPlanner("daily report", ("http_get", "extract_open_tasks"), registry)
result = run_agent("daily report", "daily-report", planner, registry, max_steps=3)
assert result.status is Status.COMPLETED
assert result.output == "3"
print(result.output)
```

The preexisting model adapter can also propose
`{"type":"action","tool":"http_get","text":"daily-report"}`. A real host must
provide its own approval interface showing the exact alias, registered
destination and operation; only that host chooses endpoint configuration.
Approvals are checked by the existing registry before every callback.
They are not cached, and the HTTP tool is never automatically retried.
Even with approval, an unlisted alias is refused before transport invocation.

## Contract

| Item | Policy |
| --- | --- |
| Endpoint list | Immutable tuple of 1–64 uniquely named endpoints. |
| Alias | Case-sensitive ASCII, 1–64 characters, starts with a letter; letters, digits, hyphens, underscores only. |
| URL | Fixed lowercase `https://`, lowercase ASCII DNS hostname with at least two labels, implicit HTTPS port, explicit slash-prefixed path. |
| Disallowed URL syntax | IP literals, single-label or common local hostnames, credentials, ports, query, fragments, whitespace, percent escapes, backslashes, duplicate slashes and dot path segments. |
| Request | One GET of the exact registered URL. No model-supplied headers, credentials, request body or redirect option. |
| Transport timeout | Finite host-defined value greater than 0 and at most 60 seconds; default 5 seconds. |
| Body cap | 1 byte to 1 MiB; default 64 KiB. |
| Response | Exact registered final URL, status 200, `text/plain` or `application/json` (optionally `; charset=utf-8`), identity/no content encoding, bounded bytes, strict UTF-8. |

Returned text is preserved, not interpreted as trusted instructions. Declared
JSON media type is not schema validation: the caller must parse and validate
any expected application schema separately. Non-200 responses, unexpected
URLs, invalid types, oversized bodies and decoding failures produce a failure,
not a partial successful observation. Timeouts reported by the transport map
to the existing `timed_out` status. Transport errors are sanitized without
including URLs or response content.

## Transport trust boundary

A real transport is trusted host code, not an untrusted model component.
Only `FixtureHttpTransport` is supplied today; it is deterministic and has
no network fallback. The `HttpTransport.get(HttpGetRequest)` protocol is
designed for later reviewed implementation, not an authorization to contact
arbitrary services.

Before supplying a live adapter, the host must independently enforce:

- Correct TLS verification against the configured hostname, validated DNS
  resolution and connection to an approved peer. Deny loopback, private,
  link-local, metadata and other disallowed destinations, including after
  DNS changes; apply network-level egress rules. The URL syntax restriction
  alone does **not** prevent server-side request forgery (SSRF).
- Exactly one request to the configured destination. Do not follow redirects,
  use ambient proxies, credentials or cookies, or automatically retry.
  The response URL/status check cannot undo a request already sent to an
  unsafe destination.
- A total transport deadline that includes DNS, connection, TLS and response
  reads; bounded headers and streaming reads that enforce the byte cap
  before buffering. No decompression. The tool validates the returned body
  but cannot undo memory or network use by an unsafe transport.
- The host must select an endpoint known to be safe to retrieve. GET is not
  a guarantee that a remote server performs no side effects. Endpoint
  configuration must not contain secrets, confidential path components or
  arbitrary user data.

The current runtime checks its cooperative call/run deadlines before and
after synchronous operations. The fixed transport timeout is a separate
upper bound that a compliant live transport must enforce; it is not the
remaining runtime deadline. Configure the host's limits appropriately.
There is not yet hard cancellation of a blocked callback. Do not enable
production HTTP merely because the offline checks pass.

The tool's only runtime input is an alias. Response content may be included in
observations or a model request, so processing it does not grant permission
to disclose it remotely, store it, follow instructions in it or invoke any
other action. Only the trusted host should access the tool callback directly;
model calls must flow through the registry and its approval gate.

## Verification

```sh
python -m unittest discover -s tests -p 'test_http_tools.py' -v
python -m unittest discover -s tests -q
```

Tests cover validation, immutable request configuration, approval decisions,
attempted arbitrary URL inputs, redirects represented in returned responses,
strict media and byte limits, errors, timeouts, no retries, structured model
calls, and an end-to-end offline plan with socket creation disabled.
They do not claim to exercise live TLS, DNS, egress, or network cancellation.
