"""Validated, deterministic sequential planning for the bounded runtime."""
from dataclasses import InitVar, dataclass

from agent.core import Action, Finish, State, ToolRegistry


class PlanError(ValueError):
    """Invalid plan definition or inconsistent execution history."""


@dataclass(frozen=True)
class SequentialPlanner:
    """Compile a trusted goal and ordered tool names into planner decisions.

    Tool names are checked against the registry at construction. The runtime
    still checks registration and permission immediately before each invocation.
    """

    goal: str
    steps: tuple[str, ...]
    registry: InitVar[ToolRegistry]

    def __post_init__(self, registry: ToolRegistry) -> None:
        if not isinstance(self.goal, str) or not self.goal.strip():
            raise PlanError("A nonempty plan goal is required")
        # The runtime counts Finish as a decision and caps the budget at 100.
        if not isinstance(self.steps, tuple) or not 1 <= len(self.steps) <= 99:
            raise PlanError("A plan needs an immutable tuple of 1 to 99 steps")
        available_tools = frozenset(registry.names)
        for name in self.steps:
            if not isinstance(name, str) or not name.strip() or name not in available_tools:
                raise PlanError("Plan contains an unregistered or invalid tool")

    @property
    def required_decisions(self) -> int:
        return len(self.steps) + 1

    def __call__(self, state: State) -> Action | Finish:
        if state.goal.strip().lower() != self.goal.strip().lower():
            raise PlanError("State goal does not match plan")
        observed = tuple(observation.tool for observation in state.observations)
        if len(observed) > len(self.steps) or observed != self.steps[:len(observed)]:
            raise PlanError("State observations do not match plan prefix")
        completed = len(observed)
        text = state.observations[-1].output if completed else state.input_text
        if completed == len(self.steps):
            return Finish(text)
        return Action(self.steps[completed], text)
