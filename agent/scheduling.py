"""Host-driven, bounded one-shot scheduling through the agent runtime."""
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from time import monotonic

from agent.core import Planner, Result, ToolRegistry, run_agent
from agent.execution import Clock, ExecutionPolicy


_TASK_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}")


def _validate_id(value: str) -> None:
    if type(value) is not str or not _TASK_ID.fullmatch(value):
        raise ValueError("Task ID must be an ASCII identifier of 1 to 64 characters")


def _utc(value: datetime) -> datetime:
    if type(value) is not datetime or value.utcoffset() is None:
        raise ValueError("An aware datetime is required")
    try:
        return value.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        raise ValueError("Datetime cannot be represented in UTC") from None


@dataclass(frozen=True)
class ScheduledTask:
    """A trusted host's explicit one-shot run request, not an agent decision."""

    id: str
    due_at: datetime
    goal: str = field(repr=False)
    input_text: str = field(repr=False)
    planner: Planner = field(repr=False)
    max_steps: int = 5
    policy: ExecutionPolicy = ExecutionPolicy()

    def __post_init__(self) -> None:
        _validate_id(self.id)
        object.__setattr__(self, "due_at", _utc(self.due_at))
        if type(self.goal) is not str or not self.goal.strip() or type(self.input_text) is not str:
            raise ValueError("A nonempty goal and string input are required")
        if not callable(self.planner):
            raise ValueError("A callable planner is required")
        if type(self.max_steps) is not int or not 1 <= self.max_steps <= 100:
            raise ValueError("max_steps must be an integer from 1 to 100")
        if type(self.policy) is not ExecutionPolicy:
            raise ValueError("A validated execution policy is required")


@dataclass(frozen=True)
class TaskRun:
    """One attempted task and its ordinary agent result."""

    task_id: str
    due_at: datetime
    result: Result = field(repr=False)


class TaskScheduler:
    """A single-host, in-memory queue; no threads, polling or automatic resume.

    Only an explicit run_due call starts work. A task is removed before its
    attempt so it is not silently repeated on a later tick.
    """

    def __init__(self, registry: ToolRegistry, *, capacity: int = 32, clock: Clock = monotonic):
        if not isinstance(registry, ToolRegistry):
            raise TypeError("A trusted tool registry is required")
        if type(capacity) is not int or not 1 <= capacity <= 128:
            raise ValueError("Capacity must be an integer from 1 to 128")
        if not callable(clock):
            raise ValueError("A callable monotonic clock is required")
        self._registry = registry
        self._clock = clock
        self._capacity = capacity
        self._pending: dict[str, ScheduledTask] = {}
        self._running = False

    def _require_idle(self) -> None:
        if self._running:
            raise RuntimeError("Cannot mutate or run the scheduler during a tick")

    def schedule(self, task: ScheduledTask) -> None:
        """Enqueue a validated request; never evict or replace a pending task."""
        self._require_idle()
        if type(task) is not ScheduledTask:
            raise ValueError("A validated scheduled task is required")
        if task.id in self._pending:
            raise ValueError("Task ID is already pending")
        if len(self._pending) >= self._capacity:
            raise ValueError("Scheduler capacity reached")
        self._pending[task.id] = task

    def cancel(self, task_id: str) -> bool:
        """Cancel a pending task; this does not interrupt a running function."""
        self._require_idle()
        _validate_id(task_id)
        return self._pending.pop(task_id, None) is not None

    def pending(self) -> tuple[ScheduledTask, ...]:
        """Inspect pending requests by due instant, then insertion order."""
        # Stable sorting preserves dict insertion order for equal instants.
        return tuple(sorted(self._pending.values(), key=lambda task: task.due_at))

    def run_due(self, now: datetime, *, max_tasks: int = 1) -> tuple[TaskRun, ...]:
        """Attempt up to max_tasks tasks due at this supplied instant, serially."""
        self._require_idle()
        now = _utc(now)
        if type(max_tasks) is not int or not 1 <= max_tasks <= 16:
            raise ValueError("max_tasks must be an integer from 1 to 16")
        due = tuple(task for task in self.pending() if task.due_at <= now)[:max_tasks]
        runs: list[TaskRun] = []
        self._running = True
        try:
            for task in due:
                del self._pending[task.id]
                result = run_agent(
                    task.goal, task.input_text, task.planner, self._registry,
                    max_steps=task.max_steps, policy=task.policy, clock=self._clock,
                )
                runs.append(TaskRun(task.id, task.due_at, result))
        finally:
            self._running = False
        return tuple(runs)
