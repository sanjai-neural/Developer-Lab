# Offline incident triage demo

This runnable example demonstrates an operational task across the existing
model-adapter, tool-registry, approval and bounded runtime interfaces. It
requires only Python (no credentials or third-party packages). The alerts are
invented, stored in the example itself, and do not describe any real service.

From the repository root:

```sh
python -m examples.incident_triage
python -m examples.incident_triage --approve-fixture
```

The first command deliberately exits 1 with `approval_required`, no executed
tools and no report. The second explicitly approves exactly the synthetic
fixture read and exits 0 with a report:

```json
{
  "status": "completed",
  "tools": ["read_demo_alerts", "summarize_demo_alerts"],
  "report": {
    "event_count": 6,
    "by_severity": {"critical": 1, "high": 2, "warning": 2, "info": 1},
    "by_service": {"api": 2, "database": 2, "worker": 2},
    "human_review_candidates": ["api", "worker"]
  },
  "error": null
}
```

The agent uses a deterministic model double, not a learned model. It proposes
one structured JSON decision at a time:

1. Request the named synthetic alert fixture (approval required).
2. Pass the accepted observation to the registered read-only summarizer.
3. Return the actual calculated report as its finish decision.

The runtime validates each decision and enforces the registry's permissions,
three-decision allowance, five-second cooperative run deadline and two-second
per-call deadline. The summary counts events by severity and service and
selects services with high or critical alerts for human review. These are
illustrative rules, not a production incident-management recommendation.
There is no incident creation, paging, remediation, file I/O, or network call.
No real external service or production incident is being accessed or assessed.

The approval flag is intentionally narrow and only suitable for this synthetic
demo. A real integration needs separately reviewed permissions, a trusted
per-call approver, input bounds, transport security and actual service
validation. A completed demo does not prove a real incident exists, that a
service is unhealthy, or that any external action happened. Its deterministic
adapter cannot reason about arbitrary goals or untrusted instructions. The
example is not a sandbox and synchronous deadlines remain cooperative.

## Verification

```sh
python -m unittest discover -s tests -p 'test_incident_demo.py' -v
python -m unittest discover -s tests -q
```
