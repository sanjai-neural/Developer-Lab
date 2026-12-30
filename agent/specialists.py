"""Host-defined serial specialist handoffs with separate tool scopes."""
import math
import re
from dataclasses import dataclass, field
from time import monotonic

from agent.core import Planner, Status, ToolRegistry, run_agent
from agent.execution import Clock, ExecutionDeadlineError, ExecutionPolicy


_STAGE_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}")
_MAX_STAGES = 16
_MAX_DECISIONS = 100
_MAX_PAYLOAD_CHARS = 1_048_576
DEFAULT_PAYLOAD_CHARS = 65_536


@dataclass(frozen=True)
class SpecialistStage:
    """One explicit host-selected specialist with its own trusted planner/scope."""

    id: str
    goal: str = field(repr=False)
    planner: Planner = field(repr=False)
    registry: ToolRegistry = field(repr=False)
    max_steps: int = 5

    def __post_init__(self) -> None:
        if type(self.id) is not str or not _STAGE_ID.fullmatch(self.id):
            raise ValueError("Invalid specialist ID")
        if type(self.goal) is not str or not self.goal.strip():
            raise ValueError("A nonempty specialist goal is required")
        if not callable(self.planner) or type(self.registry) is not ToolRegistry:
            raise ValueError("A trusted planner and concrete registry are required")
        if type(self.max_steps) is not int or not 1 <= self.max_steps <= _MAX_DECISIONS:
            raise ValueError("Invalid specialist decision budget")


@dataclass(frozen=True)
class StageOutcome:
    """Metadata about one attempted runtime; no intermediate payloads."""

    id: str
    status: Status
    observation_count: int
    output_accepted: bool


@dataclass(frozen=True)
class CoordinationResult:
    status: Status
    stages: tuple[StageOutcome, ...]
    output: str | None = field(default=None, repr=False)
    error: str | None = None


class _SharedClock:
    """Guard every child runtime clock read against one absolute deadline."""

    def __init__(self, clock: Clock, timeout: float):
        self._clock = clock
        self._last = self._read()
        self._expires = self._last + timeout
        if not math.isfinite(self._expires) or self._expires <= self._last:
            raise ValueError("Invalid coordination deadline")

    def _read(self) -> float:
        value = self._clock()
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Invalid monotonic clock")
        return value

    def __call__(self) -> float:
        value = self._read()
        if value < self._last:
            raise ValueError("Monotonic clock moved backwards")
        self._last = value
        if value >= self._expires:
            raise ExecutionDeadlineError("Coordination deadline reached")
        return value


def run_specialists(
    stages: tuple[SpecialistStage, ...],
    input_text: str,
    *,
    policy: ExecutionPolicy = ExecutionPolicy(),
    max_payload_chars: int = DEFAULT_PAYLOAD_CHARS,
    clock: Clock = monotonic,
) -> CoordinationResult:
    """Run an explicit ordered plan; pass only accepted final text to the next stage.

    Each stage starts independently with empty memory and observations. The
    caller owns trusted planners, registries and approval callbacks. No tool
    or model can dynamically select specialists through this coordinator.
    """
    if type(stages) is not tuple or not 1 <= len(stages) <= _MAX_STAGES:
        raise ValueError("Provide an immutable tuple of 1 to 16 specialist stages")
    if any(type(stage) is not SpecialistStage for stage in stages):
        raise ValueError("Invalid specialist stage")
    if len({stage.id for stage in stages}) != len(stages):
        raise ValueError("Specialist IDs must be unique")
    if len({id(stage.registry) for stage in stages}) != len(stages):
        raise ValueError("Each specialist needs a distinct registry")
    if sum(stage.max_steps for stage in stages) > _MAX_DECISIONS:
        raise ValueError("Total specialist decision budget exceeds 100")
    if type(policy) is not ExecutionPolicy or not callable(clock):
        raise ValueError("Invalid coordination policy or clock")
    if type(max_payload_chars) is not int or not 1 <= max_payload_chars <= _MAX_PAYLOAD_CHARS:
        raise ValueError("Invalid handoff character limit")
    if type(input_text) is not str or len(input_text) > max_payload_chars:
        raise ValueError("Invalid or oversized initial input")

    outcomes: list[StageOutcome] = []

    def finish(status: Status, error: str | None = None, output: str | None = None) -> CoordinationResult:
        return CoordinationResult(status, tuple(outcomes), output, error)

    try:
        shared_clock = _SharedClock(clock, policy.run_timeout_seconds)
    except Exception:
        return finish(Status.FAILED, "Invalid coordination clock")

    current = input_text
    for stage in stages:
        # Do not begin a new runtime after the shared deadline.
        try:
            shared_clock()
        except ExecutionDeadlineError:
            return finish(Status.TIMED_OUT, "Coordination deadline reached")
        except Exception:
            return finish(Status.FAILED, "Coordination clock failed")

        try:
            result = run_agent(stage.goal, current, stage.planner, stage.registry,
                               max_steps=stage.max_steps, policy=policy, clock=shared_clock)
        except ExecutionDeadlineError:
            outcomes.append(StageOutcome(stage.id, Status.TIMED_OUT, 0, False))
            return finish(Status.TIMED_OUT, "Coordination deadline reached")
        except Exception:
            outcomes.append(StageOutcome(stage.id, Status.FAILED, 0, False))
            return finish(Status.FAILED, "Specialist runtime failed")

        count = len(result.state.observations)
        if result.status is not Status.COMPLETED:
            outcomes.append(StageOutcome(stage.id, result.status, count, False))
            return finish(result.status, "Specialist did not complete")

        # A successful child result is not yet an accepted handoff. Reject
        # oversized output and results that are late at the handoff boundary.
        try:
            shared_clock()
        except ExecutionDeadlineError:
            outcomes.append(StageOutcome(stage.id, result.status, count, False))
            return finish(Status.TIMED_OUT, "Coordination deadline reached")
        except Exception:
            outcomes.append(StageOutcome(stage.id, result.status, count, False))
            return finish(Status.FAILED, "Coordination clock failed")
        if type(result.output) is not str or len(result.output) > max_payload_chars:
            outcomes.append(StageOutcome(stage.id, result.status, count, False))
            return finish(Status.FAILED, "Specialist output exceeds handoff constraints")

        outcomes.append(StageOutcome(stage.id, result.status, count, True))
        current = result.output

    return finish(Status.COMPLETED, output=current)
