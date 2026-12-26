"""Deterministic reference planner and local read-only text tools."""
from agent.core import Action, Finish, State, Tool, ToolRegistry
from agent.permissions import ToolPermission
from agent.planning import SequentialPlanner


def local_registry() -> ToolRegistry:
    return ToolRegistry((
        Tool("normalize_text", lambda text: " ".join(text.split()), ToolPermission.READ_ONLY),
        Tool("word_count", lambda text: str(len(text.split())), ToolPermission.READ_ONLY),
    ))


def _reference_plans() -> dict[str, SequentialPlanner]:
    registry = local_registry()
    return {
        goal: SequentialPlanner(goal, steps, registry)
        for goal, steps in (
            ("count words", ("word_count",)),
            ("normalize text", ("normalize_text",)),
            ("normalize and count", ("normalize_text", "word_count")),
        )
    }


_PLANS = _reference_plans()
OFFLINE_GOALS = tuple(_PLANS)


def offline_planner(state: State) -> Action | Finish:
    """Select a validated predefined plan, not an open-ended model."""
    planner = _PLANS.get(state.goal.strip().lower())
    if planner is None:
        raise ValueError("Unsupported offline goal")
    return planner(state)
