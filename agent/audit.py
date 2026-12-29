"""Opt-in, metadata-only execution evidence, without an external logging sink."""
from dataclasses import dataclass
from enum import Enum


class AuditKind(str, Enum):
    RUN_STARTED = "run_started"
    PLANNER_REQUESTED = "planner_requested"
    ACTION_SELECTED = "action_selected"
    FINISH_SELECTED = "finish_selected"
    TOOL_REJECTED = "tool_rejected"
    TOOL_SELECTED = "tool_selected"
    PERMISSION_REQUESTED = "permission_requested"
    PERMISSION_GRANTED = "permission_granted"
    PERMISSION_BLOCKED = "permission_blocked"
    ATTEMPT_REQUESTED = "attempt_requested"
    ATTEMPT_RETRY = "attempt_retry"
    ATTEMPT_FAILED = "attempt_failed"
    ATTEMPT_ACCEPTED = "attempt_accepted"
    RUN_FINISHED = "run_finished"


@dataclass(frozen=True)
class AuditEvent:
    """No goals, names, inputs, outputs, memory, or exception details."""

    sequence: int
    decision: int
    kind: AuditKind
    tool_slot: int | None = None
    attempt: int | None = None
    status: str | None = None


class _AuditRecorder:
    """Private per-run recorder; only the runtime emits fixed metadata."""

    def __init__(self) -> None:
        self.decision = 0
        self._events: list[AuditEvent] = []

    def record(
        self, kind: AuditKind, *, tool_slot: int | None = None,
        attempt: int | None = None, status: str | None = None,
    ) -> None:
        self._events.append(AuditEvent(
            len(self._events) + 1, self.decision, kind, tool_slot, attempt, status,
        ))

    def snapshot(self) -> tuple[AuditEvent, ...]:
        return tuple(self._events)
