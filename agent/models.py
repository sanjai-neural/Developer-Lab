"""Provider-neutral model boundary and an offline scripted adapter."""
import json
from dataclasses import dataclass
from typing import Protocol

from agent.core import Action, Finish, State, ToolRegistry


@dataclass(frozen=True)
class ModelRequest:
    """Only the current state and registered tool names are shared with a model."""

    state: State
    tool_names: tuple[str, ...]


class ModelAdapter(Protocol):
    def respond(self, request: ModelRequest) -> str:
        """Return one JSON decision, without calling tools."""


class ModelResponseError(ValueError):
    """A response is not a valid decision within the advertised tool set."""


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ModelResponseError("Duplicate decision key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ModelResponseError("Nonstandard JSON constant")


def parse_decision(response: str, tool_names: tuple[str, ...]) -> Action | Finish:
    """Accept only one exact, string-valued action or finish object."""
    if not isinstance(response, str):
        raise ModelResponseError("Decision must be JSON text")
    try:
        value = json.loads(response, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        raise ModelResponseError("Invalid decision JSON") from None
    if not isinstance(value, dict):
        raise ModelResponseError("Decision must be an object")
    if value.get("type") == "action":
        if set(value) != {"type", "tool", "text"}:
            raise ModelResponseError("Invalid action fields")
        if not isinstance(value["tool"], str) or not isinstance(value["text"], str):
            raise ModelResponseError("Action fields must be strings")
        if value["tool"] not in tool_names:
            raise ModelResponseError("Tool is not registered")
        return Action(value["tool"], value["text"])
    if value.get("type") == "finish":
        if set(value) != {"type", "output"} or not isinstance(value["output"], str):
            raise ModelResponseError("Invalid finish fields")
        return Finish(value["output"])
    raise ModelResponseError("Unknown decision type")


@dataclass(frozen=True)
class ModelPlanner:
    """Adapt model responses to the runtime's existing planner protocol."""

    model: ModelAdapter
    registry: ToolRegistry

    def __call__(self, state: State) -> Action | Finish:
        request = ModelRequest(state, self.registry.names)
        return parse_decision(self.model.respond(request), request.tool_names)


class ScriptedModel:
    """Consume one predetermined response per call; create a fresh instance per run."""

    def __init__(self, responses: tuple[str, ...]):
        self._responses = iter(responses)

    def respond(self, request: ModelRequest) -> str:
        try:
            return next(self._responses)
        except StopIteration:
            raise ModelResponseError("Scripted responses exhausted") from None
