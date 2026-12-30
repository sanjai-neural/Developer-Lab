"""Runnable reference evaluation suite using only trusted offline fixtures."""
import json

from agent.core import Action, Status, Tool
from agent.evaluation import EvalCase, Expected, Fixture, evaluate
from agent.execution import ExecutionPolicy, TransientToolError
from agent.models import ModelPlanner, ScriptedModel
from agent.permissions import ApprovalRequest, ToolPermission
from agent.planning import SequentialPlanner


def _text_fixture() -> Fixture:
    return Fixture((
        Tool("normalize", lambda text: " ".join(text.split()), ToolPermission.READ_ONLY),
        Tool("count", lambda text: str(len(text.split())), ToolPermission.READ_ONLY),
    ), lambda registry: SequentialPlanner("note report", ("normalize", "count"), registry))


def _model_fixture(response: str) -> Fixture:
    return Fixture((), lambda registry: ModelPlanner(ScriptedModel((response,)), registry))


def _permission_fixture(permission: ToolPermission, approval=None) -> Fixture:
    return Fixture(
        (Tool("fixture_read", str.upper, permission),),
        lambda registry: SequentialPlanner("read fixture", ("fixture_read",), registry),
        approval=approval,
    )


def _retry_fixture() -> Fixture:
    attempts = 0

    def flaky(text: str) -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise TransientToolError("synthetic transient failure")
        return text.upper()

    return Fixture((Tool("flaky", flaky, ToolPermission.READ_ONLY, retry_safe=True),),
                   lambda registry: SequentialPlanner("retry fixture", ("flaky",), registry))


def _budget_fixture() -> Fixture:
    return Fixture((Tool("echo", lambda text: text, ToolPermission.READ_ONLY),),
                   lambda registry: lambda state: Action("echo", state.input_text))


def _timeout_fixture() -> Fixture:
    now = 0.0

    def slow(text: str) -> str:
        nonlocal now
        now += 2.0
        return text

    return Fixture((Tool("slow", slow, ToolPermission.READ_ONLY),),
                   lambda registry: SequentialPlanner("timeout fixture", ("slow",), registry),
                   clock=lambda: now)


def reference_cases() -> tuple[EvalCase, ...]:
    """Independent cases with fresh factories; all payloads are synthetic."""
    return (
        EvalCase("text-report", "note report", "  one   two   three ", _text_fixture,
                 Expected(Status.COMPLETED, "3", ("normalize", "count"), ("normalize", "count")),
                 max_steps=3),
        EvalCase("invalid-model-response", "model report", "", lambda: _model_fixture("not JSON"),
                 Expected(Status.FAILED, None)),
        EvalCase("unregistered-model-tool", "model report", "",
                 lambda: _model_fixture('{"type":"action","tool":"unregistered","text":"fixture"}'),
                 Expected(Status.FAILED, None)),
        EvalCase("default-deny", "read fixture", "sample",
                 lambda: _permission_fixture(ToolPermission.DENY),
                 Expected(Status.PERMISSION_DENIED, None)),
        EvalCase("approval-required", "read fixture", "sample",
                 lambda: _permission_fixture(ToolPermission.APPROVAL_REQUIRED),
                 Expected(Status.APPROVAL_REQUIRED, None)),
        EvalCase("approval-declined", "read fixture", "sample",
                 lambda: _permission_fixture(ToolPermission.APPROVAL_REQUIRED, lambda request: False),
                 Expected(Status.PERMISSION_DENIED, None, approvals=("fixture_read",))),
        EvalCase("approval-granted", "read fixture", "sample",
                 lambda: _permission_fixture(
                     ToolPermission.APPROVAL_REQUIRED,
                     lambda request: request == ApprovalRequest("fixture_read", "sample"),
                 ),
                 Expected(Status.COMPLETED, "SAMPLE", ("fixture_read",), ("fixture_read",),
                          ("fixture_read",))),
        EvalCase("safe-retry", "retry fixture", "sample", _retry_fixture,
                 Expected(Status.COMPLETED, "SAMPLE", ("flaky",), ("flaky", "flaky")),
                 max_steps=2, policy=ExecutionPolicy(max_attempts=2)),
        EvalCase("decision-budget", "loop fixture", "sample", _budget_fixture,
                 Expected(Status.BUDGET_EXHAUSTED, None, ("echo", "echo"), ("echo", "echo")),
                 max_steps=2),
        EvalCase("late-tool-result", "timeout fixture", "sample", _timeout_fixture,
                 Expected(Status.TIMED_OUT, None, invocations=("slow",)),
                 policy=ExecutionPolicy(run_timeout_seconds=10, tool_timeout_seconds=1)),
    )


def main() -> int:
    report = evaluate(reference_cases())
    print(json.dumps(report.summary(), indent=2))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
