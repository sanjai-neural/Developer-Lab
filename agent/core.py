"""Bounded planning and execution of explicitly registered local tools."""
from dataclasses import dataclass, replace
from enum import Enum
from time import monotonic
from typing import Callable, Protocol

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
        deadline: Deadline | None = None,
    ) -> str:
        if not isinstance(action.tool, str) or not isinstance(action.text, str):
            raise ValueError("Tool name and input must be strings")
        tool = self._tools.get(action.tool)
        if tool is None:
            raise ValueError("Unknown tool")
        call_deadline = (deadline.child(policy.tool_timeout_seconds) if deadline is not None
                         else Deadline.after(policy.tool_timeout_seconds))
        call_deadline.invoke(require_permission, tool.permission, ApprovalRequest(action.tool, action.text),
                             self._approval)
        attempts = policy.max_attempts if tool.retry_safe else 1
        for attempt in range(attempts):
            try:
                result = call_deadline.invoke(tool.execute, action.text)
            except TransientToolError:
                if attempt + 1 == attempts:
                    raise
                continue
            if not isinstance(result, str):
                raise TypeError("Tool output must be a string")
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
) -> Result:
    """Bound planner decisions, cooperative deadlines and opt-in safe retries."""
    if type(max_steps) is not int or not 1 <= max_steps <= 100:
        raise ValueError("max_steps must be an integer from 1 to 100")
    if not isinstance(goal, str) or not goal.strip() or not isinstance(input_text, str):
        raise ValueError("A nonempty goal and string input are required")
    if type(memory) is not MemorySnapshot:
        raise ValueError("Memory must be a validated snapshot")
    state = State(goal, input_text, memory=memory)
    deadline = Deadline.after(policy.run_timeout_seconds, clock)
    for _ in range(max_steps):
        try:
            decision = deadline.invoke(planner, state)
            if isinstance(decision, Finish):
                if not isinstance(decision.output, str):
                    raise ValueError("Finish output must be a string")
                return Result(Status.COMPLETED, state, output=decision.output)
            if not isinstance(decision, Action):
                raise ValueError("Planner must return Action or Finish")
            output = registry.call(decision, policy=policy, deadline=deadline)
        except ExecutionDeadlineError:
            return Result(Status.TIMED_OUT, state, error="Execution deadline reached")
        except ApprovalRequiredError:
            return Result(Status.APPROVAL_REQUIRED, state, error="Human approval required")
        except PermissionDeniedError:
            return Result(Status.PERMISSION_DENIED, state, error="Tool permission denied")
        except Exception as exc:
            # Avoid exposing potentially sensitive exception text to callers.
            return Result(Status.FAILED, state, error=f"Execution failed: {type(exc).__name__}")
        state = replace(state, observations=state.observations + (Observation(decision.tool, output),))
    return Result(Status.BUDGET_EXHAUSTED, state, error="Decision budget exhausted")
