"""Reusable, deterministic data-flow workflows for the existing agent runtime."""
import json
import re
from dataclasses import InitVar, dataclass

from agent.core import Action, Finish, State, ToolRegistry
from agent.planning import PlanError


INPUT_SOURCE = "$input"
_STEP_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}")


@dataclass(frozen=True)
class WorkflowStep:
    """A named tool invocation with explicit data dependencies.

    One source is passed verbatim. Multiple sources become a JSON object whose
    keys are source IDs and whose values are the corresponding strings.
    """

    id: str
    tool: str
    sources: tuple[str, ...] = (INPUT_SOURCE,)


@dataclass(frozen=True)
class WorkflowPlanner:
    """Validate the entire ordered DAG before producing any tool decisions.

    Each dependency must be the initial input or an earlier step. The final
    step supplies the result; all other steps must contribute to it. Execution
    remains serial, and the existing runtime owns permissions and budgets.
    """

    goal: str
    steps: tuple[WorkflowStep, ...]
    registry: InitVar[ToolRegistry]

    def __post_init__(self, registry: ToolRegistry) -> None:
        if type(self.goal) is not str or not self.goal.strip():
            raise PlanError("A nonempty workflow goal is required")
        if type(self.steps) is not tuple or not 1 <= len(self.steps) <= 99:
            raise PlanError("A workflow needs an immutable tuple of 1 to 99 steps")
        tools = frozenset(registry.names)
        available = {INPUT_SOURCE}
        for step in self.steps:
            if type(step) is not WorkflowStep:
                raise PlanError("Invalid workflow step")
            if (type(step.id) is not str or not _STEP_ID.fullmatch(step.id)
                    or step.id in available):
                raise PlanError("Invalid or duplicate workflow step ID")
            if type(step.tool) is not str or step.tool not in tools:
                raise PlanError("Workflow contains an unregistered or invalid tool")
            if (type(step.sources) is not tuple or not 1 <= len(step.sources) <= len(available)
                    or any(type(source) is not str or source not in available for source in step.sources)
                    or len(set(step.sources)) != len(step.sources)):
                raise PlanError("Workflow sources must be unique initial input or earlier step IDs")
            available.add(step.id)

        # Reject disconnected steps rather than silently executing unnecessary tools.
        required = {self.steps[-1].id}
        for step in reversed(self.steps):
            if step.id not in required:
                raise PlanError("Every workflow step must contribute to the final result")
            required.update(step.sources)

    @property
    def required_decisions(self) -> int:
        """Every tool invocation and the final Finish consume one decision."""
        return len(self.steps) + 1

    def __call__(self, state: State) -> Action | Finish:
        if state.goal.strip().lower() != self.goal.strip().lower():
            raise PlanError("State goal does not match workflow")

        completed = len(state.observations)
        if completed > len(self.steps) or any(
            observation.tool != step.tool or not isinstance(observation.output, str)
            for step, observation in zip(self.steps, state.observations)
        ):
            raise PlanError("State observations do not match workflow prefix")

        if completed == len(self.steps):
            return Finish(state.observations[-1].output)

        # Bind by step ID, not tool name: multiple steps may invoke the same tool.
        values = {INPUT_SOURCE: state.input_text}
        values.update(
            (step.id, observation.output)
            for step, observation in zip(self.steps, state.observations)
        )
        step = self.steps[completed]
        if len(step.sources) == 1:
            text = values[step.sources[0]]
        else:
            text = json.dumps(
                {source: values[source] for source in step.sources}, separators=(",", ":")
            )
        return Action(step.tool, text)
