"""Deterministic reference planner and local read-only text tools."""
from agent.core import Action, Finish, State, Tool, ToolRegistry
from agent.permissions import ToolPermission


_GOALS = {
    "count words": ("word_count",),
    "normalize text": ("normalize_text",),
    "normalize and count": ("normalize_text", "word_count"),
}


def offline_planner(state: State) -> Action | Finish:
    """Select a predefined workflow; intentionally not an LLM or open-ended parser."""
    steps = _GOALS.get(state.goal.strip().lower())
    if steps is None:
        raise ValueError("Unsupported offline goal")
    completed = len(state.observations)
    text = state.observations[-1].output if completed else state.input_text
    if completed >= len(steps):
        return Finish(text)
    return Action(steps[completed], text)


def local_registry() -> ToolRegistry:
    return ToolRegistry((
        Tool("normalize_text", lambda text: " ".join(text.split()), ToolPermission.READ_ONLY),
        Tool("word_count", lambda text: str(len(text.split())), ToolPermission.READ_ONLY),
    ))
