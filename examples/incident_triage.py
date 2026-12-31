"""Demonstrate approval-gated incident triage with synthetic, in-memory alerts."""
import argparse
import json

from agent.core import Result, Status, Tool, ToolRegistry, run_agent
from agent.execution import ExecutionPolicy
from agent.models import ModelPlanner, ModelRequest
from agent.permissions import ApprovalCallback, ApprovalRequest, ToolPermission


GOAL = "summarize synthetic incident alerts"
FIXTURE = "demo-alerts"
READ_TOOL = "read_demo_alerts"
REPORT_TOOL = "summarize_demo_alerts"

# This is invented data, not a snapshot of any real system.
_ALERTS = (
    ("api", "critical"), ("api", "warning"), ("worker", "high"),
    ("worker", "high"), ("database", "warning"), ("database", "info"),
)
_LEVELS = ("critical", "high", "warning", "info")
_SERVICES = frozenset(("api", "worker", "database"))


def read_fixture(alias: str) -> str:
    """Return the named synthetic fixture; never read a file or service."""
    if alias != FIXTURE:
        raise ValueError("Unknown demo fixture")
    return json.dumps([{"service": service, "severity": severity}
                       for service, severity in _ALERTS])


def summarize_alerts(text: str) -> str:
    """Compute counts and review candidates from the actual observed alerts."""
    if len(text) > 8192:
        raise ValueError("Demo input exceeds limit")
    alerts = json.loads(text)
    if type(alerts) is not list or len(alerts) > 32:
        raise ValueError("Invalid demo alert collection")
    counts = dict.fromkeys(_LEVELS, 0)
    services: dict[str, int] = {}
    priority: set[str] = set()
    for alert in alerts:
        if (type(alert) is not dict or set(alert) != {"service", "severity"}
                or type(alert["service"]) is not str or alert["service"] not in _SERVICES
                or type(alert["severity"]) is not str or alert["severity"] not in counts):
            raise ValueError("Invalid demo alert")
        service, severity = alert["service"], alert["severity"]
        counts[severity] += 1
        services[service] = services.get(service, 0) + 1
        if severity in ("critical", "high"):
            priority.add(service)
    return json.dumps({
        "event_count": len(alerts),
        "by_severity": counts,
        "by_service": services,
        "human_review_candidates": sorted(priority),
    }, sort_keys=True)


class IncidentDemoAdapter:
    """Offline deterministic model double: read, summarize, then finish.

    The exact tool output, not a scripted expected answer, drives the next
    decision. The host owns the fixed goal and registry.
    """

    def respond(self, request: ModelRequest) -> str:
        state = request.state
        observed = tuple(item.tool for item in state.observations)
        if state.goal != GOAL or state.input_text != FIXTURE:
            raise ValueError("Unsupported demo request")
        if not observed:
            return json.dumps({"type": "action", "tool": READ_TOOL, "text": state.input_text})
        if observed == (READ_TOOL,):
            return json.dumps({"type": "action", "tool": REPORT_TOOL,
                               "text": state.observations[-1].output})
        if observed == (READ_TOOL, REPORT_TOOL):
            return json.dumps({"type": "finish", "output": state.observations[-1].output})
        raise ValueError("Unexpected demo observation history")


def approve_demo_fixture(request: ApprovalRequest) -> bool:
    """Only authorize this exact synthetic read; no general approval."""
    return request == ApprovalRequest(READ_TOOL, FIXTURE)


def run_demo(*, approval: ApprovalCallback | None = None) -> Result:
    """Run a fresh, bounded, offline example; default is no approval."""
    registry = ToolRegistry((
        Tool(READ_TOOL, read_fixture, ToolPermission.APPROVAL_REQUIRED),
        Tool(REPORT_TOOL, summarize_alerts, ToolPermission.READ_ONLY),
    ), approval=approval)
    planner = ModelPlanner(IncidentDemoAdapter(), registry)
    return run_agent(GOAL, FIXTURE, planner, registry, max_steps=3,
                     policy=ExecutionPolicy(run_timeout_seconds=5, tool_timeout_seconds=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approve-fixture", action="store_true",
                        help="Explicitly permit reading only the named synthetic fixture")
    args = parser.parse_args(argv)
    result = run_demo(approval=approve_demo_fixture if args.approve_fixture else None)
    report = json.loads(result.output) if result.status is Status.COMPLETED else None
    print(json.dumps({
        "status": result.status.value,
        "tools": [item.tool for item in result.state.observations],
        "report": report,
        "error": result.error,
    }, sort_keys=True))
    return 0 if result.status is Status.COMPLETED else 1


if __name__ == "__main__":
    raise SystemExit(main())
