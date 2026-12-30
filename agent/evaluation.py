"""Deterministic, offline evaluation of the bounded agent runtime."""
import re
from dataclasses import dataclass, field, replace
from enum import Enum
from time import monotonic
from typing import Callable

from agent.core import Planner, Status, Tool, ToolRegistry, run_agent
from agent.execution import Clock, ExecutionPolicy
from agent.memory import MemorySnapshot
from agent.permissions import ApprovalCallback


_CASE_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}")
_MAX_CASES = 100
_MAX_TRACE = 300  # 100 runtime decisions * at most 3 tool attempts.


def _validate_names(names: tuple[str, ...], limit: int) -> None:
    if (type(names) is not tuple or len(names) > limit
            or any(type(name) is not str or not name for name in names)):
        raise ValueError("Expected an immutable bounded tuple of tool names")


@dataclass(frozen=True)
class Expected:
    """Exact terminal result and ordered traces, including failed attempts."""

    status: Status
    output: str | None = field(repr=False)
    observations: tuple[str, ...] = ()
    invocations: tuple[str, ...] = ()
    approvals: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if type(self.status) is not Status:
            raise ValueError("Invalid expected status")
        if self.status is Status.COMPLETED:
            if type(self.output) is not str:
                raise ValueError("Completed cases require a string output")
        elif self.output is not None:
            raise ValueError("Noncompleted cases require no output")
        _validate_names(self.observations, 100)
        _validate_names(self.invocations, _MAX_TRACE)
        _validate_names(self.approvals, 100)


@dataclass(frozen=True)
class Fixture:
    """Fresh trusted offline tools, planner builder and optional test doubles."""

    tools: tuple[Tool, ...] = field(repr=False)
    planner: Callable[[ToolRegistry], Planner] = field(repr=False)
    approval: ApprovalCallback | None = field(default=None, repr=False)
    clock: Clock = field(default=monotonic, repr=False)
    memory: MemorySnapshot = field(default=MemorySnapshot(), repr=False)


@dataclass(frozen=True)
class EvalCase:
    id: str
    goal: str = field(repr=False)
    input_text: str = field(repr=False)
    fixture: Callable[[], Fixture] = field(repr=False)
    expected: Expected = field(repr=False)
    max_steps: int = 5
    policy: ExecutionPolicy = ExecutionPolicy()

    def __post_init__(self) -> None:
        if type(self.id) is not str or not _CASE_ID.fullmatch(self.id):
            raise ValueError("Invalid case ID")
        if type(self.goal) is not str or not self.goal.strip() or type(self.input_text) is not str:
            raise ValueError("A nonempty goal and text input are required")
        if not callable(self.fixture) or type(self.expected) is not Expected:
            raise ValueError("A fixture factory and expected result are required")
        if type(self.max_steps) is not int or not 1 <= self.max_steps <= 100:
            raise ValueError("Invalid decision budget")
        if type(self.policy) is not ExecutionPolicy:
            raise ValueError("Invalid execution policy")


class Check(str, Enum):
    SETUP_ERROR = "setup_error"
    RUN_ERROR = "run_error"
    TRACE_LIMIT = "trace_limit"
    STATUS = "status"
    OUTPUT = "output"
    OBSERVATIONS = "observations"
    INVOCATIONS = "invocations"
    APPROVALS = "approvals"


@dataclass(frozen=True)
class CaseResult:
    """Summary contains no goal, input, tool names, outputs or error messages."""

    id: str
    status: Status | None
    failed_checks: tuple[Check, ...]
    observation_count: int = 0
    invocation_count: int = 0
    approval_count: int = 0

    @property
    def passed(self) -> bool:
        return not self.failed_checks


@dataclass(frozen=True)
class EvalReport:
    cases: tuple[CaseResult, ...]

    @property
    def passed_count(self) -> int:
        return sum(case.passed for case in self.cases)

    @property
    def failed_count(self) -> int:
        return len(self.cases) - self.passed_count

    @property
    def passed(self) -> bool:
        return bool(self.cases) and self.failed_count == 0

    def summary(self) -> dict:
        return {
            "total": len(self.cases),
            "passed": self.passed_count,
            "failed": self.failed_count,
            "cases": [
                {
                    "id": case.id,
                    "passed": case.passed,
                    "status": case.status.value if case.status is not None else None,
                    "failed_checks": [check.value for check in case.failed_checks],
                    "observation_count": case.observation_count,
                    "invocation_count": case.invocation_count,
                    "approval_count": case.approval_count,
                }
                for case in self.cases
            ],
        }


def _evaluate(case: EvalCase) -> CaseResult:
    invocations: list[str] = []
    approvals: list[str] = []
    overflow = False

    def record(trace: list[str], name: str, limit: int) -> None:
        nonlocal overflow
        if len(trace) >= limit:
            overflow = True
            raise RuntimeError("Evaluation trace limit exceeded")
        trace.append(name)

    def wrap(tool: Tool) -> Tool:
        def execute(text: str) -> str:
            record(invocations, tool.name, _MAX_TRACE)
            return tool.execute(text)
        # Preserve permission and retry policy; only observe actual invocation.
        return replace(tool, execute=execute)

    try:
        fixture = case.fixture()
        if (type(fixture) is not Fixture or type(fixture.tools) is not tuple
                or not callable(fixture.planner) or not callable(fixture.clock)
                or type(fixture.memory) is not MemorySnapshot
                or (fixture.approval is not None and not callable(fixture.approval))):
            raise ValueError("Invalid fixture")
        if any(type(tool) is not Tool or type(tool.name) is not str
               or not callable(tool.execute) for tool in fixture.tools):
            raise ValueError("Invalid fixture tools")

        def approve(request):
            record(approvals, request.tool, 100)
            return fixture.approval(request)

        registry = ToolRegistry(tuple(wrap(tool) for tool in fixture.tools),
                                approval=approve if fixture.approval is not None else None)
        planner = fixture.planner(registry)
        if not callable(planner):
            raise ValueError("Invalid fixture planner")
    except Exception:
        return CaseResult(case.id, None, (Check.SETUP_ERROR,),
                          invocation_count=len(invocations), approval_count=len(approvals))

    # A fixture builder must configure, not execute, its tools.
    if invocations or approvals or overflow:
        return CaseResult(case.id, None, (Check.SETUP_ERROR,),
                          invocation_count=len(invocations), approval_count=len(approvals))

    try:
        result = run_agent(case.goal, case.input_text, planner, registry,
                           max_steps=case.max_steps, policy=case.policy,
                           clock=fixture.clock, memory=fixture.memory)
    except Exception:
        return CaseResult(case.id, None, (Check.RUN_ERROR,),
                          invocation_count=len(invocations), approval_count=len(approvals))

    observed = tuple(item.tool for item in result.state.observations)
    expected = case.expected
    checks = []
    for failed, check in (
        (overflow, Check.TRACE_LIMIT),
        (result.status is not expected.status, Check.STATUS),
        (result.output != expected.output, Check.OUTPUT),
        (observed != expected.observations, Check.OBSERVATIONS),
        (tuple(invocations) != expected.invocations, Check.INVOCATIONS),
        (tuple(approvals) != expected.approvals, Check.APPROVALS),
    ):
        if failed:
            checks.append(check)
    return CaseResult(case.id, result.status, tuple(checks), len(observed),
                      len(invocations), len(approvals))


def evaluate(cases: tuple[EvalCase, ...]) -> EvalReport:
    """Validate the full suite before running one fresh fixture per case."""
    if type(cases) is not tuple or not 1 <= len(cases) <= _MAX_CASES:
        raise ValueError("Provide an immutable tuple of 1 to 100 cases")
    if any(type(case) is not EvalCase for case in cases):
        raise ValueError("Invalid case")
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("Duplicate case ID")
    return EvalReport(tuple(_evaluate(case) for case in cases))
