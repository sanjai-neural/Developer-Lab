"""Bounded planning and execution of explicitly registered local tools."""
from dataclasses import dataclass, field, replace
from enum import Enum
from time import monotonic
from typing import Callable, Protocol

from agent.audit import AuditEvent, AuditKind, _AuditRecorder
from agent.execution import Clock, Deadline, ExecutionDeadlineError, ExecutionPolicy, TransientToolError
from agent.memory import MemorySnapshot

from agent.permissions import (
    ApprovalCallback, ApprovalRequest, ApprovalRequiredError, PermissionDeniedError,
    ToolPermission, require_permission,
)


class Status(str, Enum):
    COMPLETED = "completed"
    FAILED = "failed"
    BUDGET_EXHAUSTED = "budget_exhausted"
    APPROVAL_REQUIRED = "approval_required"
    PERMISSION_DENIED = "permission_denied"
    TIMED_OUT = "timed_out"


@dataclass(frozen=True)
class Action:
    tool: str
    text: str


@dataclass(frozen=True)
class Finish:
    output: str


@dataclass(frozen=True)
class Observation:
    tool: str
    output: str


@dataclass(frozen=True)
class State:
    goal: str
    input_text: str
    observations: tuple[Observation, ...] = ()
    memory: MemorySnapshot = MemorySnapshot()


@dataclass(frozen=True)
class Result:
    status: Status
    state: State
    output: str | None = None
    error: str | None = None
    audit_events: tuple[AuditEvent, ...] = field(default=(), repr=False)


class Planner(Protocol):
    def __call__(self, state: State) -> Action | Finish: ...


@dataclass(frozen=True)
class Tool:
    name: str
    execute: Callable[[str], str]
    permission: ToolPermission = ToolPermission.DENY
    retry_safe: bool = False


class ToolRegistry:
    """Explicit allowlist with a fail-closed permission check for each call."""

    def __init__(self, tools: tuple[Tool, ...], *, approval: ApprovalCallback | None = None):
        if approval is not None and not callable(approval):
            raise TypeError("Approval callback must be callable")
        self._approval = approval
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            if not tool.name or tool.name in self._tools:
                raise ValueError("Tool names must be nonempty and unique")
            if not isinstance(tool.permission, ToolPermission):
                raise ValueError("Invalid tool permission")
            if type(tool.retry_safe) is not bool or (tool.retry_safe and tool.permission is not ToolPermission.READ_ONLY):
                raise ValueError("Only explicitly read-only tools can be retry-safe")
            self._tools[tool.name] = tool

    @property
    def names(self) -> tuple[str, ...]:
        """Expose only registered names, never executable tool objects."""
        return tuple(self._tools)

    def call(
        self, action: Action, *, policy: ExecutionPolicy = ExecutionPolicy(),
        deadline: Deadline | None = None, _audit: _AuditRecorder | None = None,
    ) -> str:
        if not isinstance(action.tool, str) or not isinstance(action.text, str):
            if _audit is not None:
                _audit.record(AuditKind.TOOL_REJECTED)
            raise ValueError("Tool name and input must be strings")
        tool = self._tools.get(action.tool)
        if tool is None:
            if _audit is not None:
                _audit.record(AuditKind.TOOL_REJECTED)
            raise ValueError("Unknown tool")
        # Record the registered slot, never a potentially sensitive tool name.
        slot = tuple(self._tools).index(tool.name) if _audit is not None else None
        if _audit is not None:
            _audit.record(AuditKind.TOOL_SELECTED, tool_slot=slot)
        call_deadline = (deadline.child(policy.tool_timeout_seconds) if deadline is not None
                         else Deadline.after(policy.tool_timeout_seconds))
        if _audit is not None:
            _audit.record(AuditKind.PERMISSION_REQUESTED, tool_slot=slot)
        try:
            call_deadline.invoke(require_permission, tool.permission, ApprovalRequest(action.tool, action.text),
                                 self._approval)
        except Exception:
            if _audit is not None:
                _audit.record(AuditKind.PERMISSION_BLOCKED, tool_slot=slot)
            raise
        if _audit is not None:
            _audit.record(AuditKind.PERMISSION_GRANTED, tool_slot=slot)
        attempts = policy.max_attempts if tool.retry_safe else 1
        for attempt in range(1, attempts + 1):
            if _audit is not None:
                _audit.record(AuditKind.ATTEMPT_REQUESTED, tool_slot=slot, attempt=attempt)
            try:
                result = call_deadline.invoke(tool.execute, action.text)
                if not isinstance(result, str):
                    raise TypeError("Tool output must be a string")
            except TransientToolError:
                if _audit is not None:
                    _audit.record(AuditKind.ATTEMPT_RETRY if attempt < attempts else AuditKind.ATTEMPT_FAILED,
                                  tool_slot=slot, attempt=attempt)
                if attempt == attempts:
                    raise
                continue
            except Exception:
                if _audit is not None:
                    _audit.record(AuditKind.ATTEMPT_FAILED, tool_slot=slot, attempt=attempt)
                raise
            if _audit is not None:
                _audit.record(AuditKind.ATTEMPT_ACCEPTED, tool_slot=slot, attempt=attempt)
            return result
        raise AssertionError("No tool attempt executed")


def run_agent(
    goal: str,
    input_text: str,
    planner: Planner,
    registry: ToolRegistry,
    *,
    max_steps: int = 5,
    policy: ExecutionPolicy = ExecutionPolicy(),
    clock: Clock = monotonic,
    memory: MemorySnapshot = MemorySnapshot(),
    audit: bool = False,
) -> Result:
    """Bound planner decisions, cooperative deadlines and opt-in safe retries."""
    if type(max_steps) is not int or not 1 <= max_steps <= 100:
        raise ValueError("max_steps must be an integer from 1 to 100")
    if not isinstance(goal, str) or not goal.strip() or not isinstance(input_text, str):
        raise ValueError("A nonempty goal and string input are required")
    if type(memory) is not MemorySnapshot:
        raise ValueError("Memory must be a validated snapshot")
    if type(audit) is not bool:
        raise ValueError("audit must be a boolean")
    state = State(goal, input_text, memory=memory)
    deadline = Deadline.after(policy.run_timeout_seconds, clock)
    recorder = _AuditRecorder() if audit else None
    if recorder is not None:
        recorder.record(AuditKind.RUN_STARTED)

    def finish(status: Status, *, output: str | None = None, error: str | None = None) -> Result:
        if recorder is not None:
            recorder.record(AuditKind.RUN_FINISHED, status=status.value)
        return Result(status, state, output=output, error=error,
                      audit_events=recorder.snapshot() if recorder is not None else ())

    for step in range(1, max_steps + 1):
        if recorder is not None:
            recorder.decision = step
            recorder.record(AuditKind.PLANNER_REQUESTED)
        try:
            decision = deadline.invoke(planner, state)
            if isinstance(decision, Finish):
                if not isinstance(decision.output, str):
                    raise ValueError("Finish output must be a string")
                if recorder is not None:
                    recorder.record(AuditKind.FINISH_SELECTED)
                return finish(Status.COMPLETED, output=decision.output)
            if not isinstance(decision, Action):
                raise ValueError("Planner must return Action or Finish")
            if recorder is not None:
                recorder.record(AuditKind.ACTION_SELECTED)
                output = registry.call(decision, policy=policy, deadline=deadline, _audit=recorder)
            else:
                output = registry.call(decision, policy=policy, deadline=deadline)
        except ExecutionDeadlineError:
            return finish(Status.TIMED_OUT, error="Execution deadline reached")
        except ApprovalRequiredError:
            return finish(Status.APPROVAL_REQUIRED, error="Human approval required")
        except PermissionDeniedError:
            return finish(Status.PERMISSION_DENIED, error="Tool permission denied")
        except Exception as exc:
            # Avoid exposing potentially sensitive exception text to callers.
            return finish(Status.FAILED, error=f"Execution failed: {type(exc).__name__}")
        state = replace(state, observations=state.observations + (Observation(decision.tool, output),))
    return finish(Status.BUDGET_EXHAUSTED, error="Decision budget exhausted")
