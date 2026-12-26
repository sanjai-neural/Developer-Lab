"""Cooperative execution deadlines for trusted synchronous functions."""
from dataclasses import dataclass
from time import monotonic
from typing import Callable, ParamSpec, TypeVar


Clock = Callable[[], float]
P = ParamSpec("P")
T = TypeVar("T")


class TransientToolError(RuntimeError):
    """Trusted tool explicitly reports a temporary error eligible for safe retry."""


class ExecutionDeadlineError(TimeoutError):
    """A deadline was reached before or after a synchronous operation."""


@dataclass(frozen=True)
class ExecutionPolicy:
    run_timeout_seconds: float = 30.0
    tool_timeout_seconds: float = 10.0
    max_attempts: int = 1

    def __post_init__(self) -> None:
        for seconds in (self.run_timeout_seconds, self.tool_timeout_seconds):
            if type(seconds) not in (float, int) or not 0 < seconds <= 3600:
                raise ValueError("Timeouts must be finite numbers greater than 0 and at most 3600")
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 3:
            raise ValueError("max_attempts must be an integer from 1 to 3")


@dataclass(frozen=True)
class Deadline:
    expires_at: float
    clock: Clock = monotonic

    @classmethod
    def after(cls, seconds: float, clock: Clock = monotonic) -> "Deadline":
        return cls(clock() + seconds, clock)

    def child(self, seconds: float) -> "Deadline":
        return Deadline(min(self.expires_at, self.clock() + seconds), self.clock)

    def check(self) -> None:
        if self.clock() >= self.expires_at:
            raise ExecutionDeadlineError("Execution deadline reached")

    def invoke(self, operation: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
        """Check before and after a call, including when it raises.

        This cannot interrupt arbitrary synchronous functions while they run.
        """
        self.check()
        try:
            result = operation(*args, **kwargs)
        except Exception:
            self.check()
            raise
        self.check()
        return result
