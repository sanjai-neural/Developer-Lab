"""Provider-neutral model boundary and an offline scripted adapter."""
import json
from dataclasses import dataclass
from typing import Protocol

from agent.core import Action, Finish, State, ToolRegistry


MAX_MODEL_RESPONSE_BYTES = 512 * 1024
MAX_DECISION_TEXT_BYTES = 64 * 1024
MAX_TOOL_NAME_BYTES = 256


@dataclass(frozen=True)
class ModelRequest:
    """Current state (including explicitly supplied memory) and tool names."""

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


def _bounded_utf8(value: str, limit: int) -> None:
    """Reject oversized or invalid Unicode without including the input in errors."""
    if type(value) is not str:
        raise ModelResponseError("Decision fields must be text")
    # Every valid Unicode code point uses at least one UTF-8 byte. Avoid an
    # unbounded encoded copy for a string already known to exceed the limit.
    if len(value) > limit:
        raise ModelResponseError("Decision exceeds byte limit")
    try:
        size = len(value.encode("utf-8", errors="strict"))
    except UnicodeError:
        raise ModelResponseError("Decision is not valid UTF-8 text") from None
    if size > limit:
        raise ModelResponseError("Decision exceeds byte limit")


def parse_decision(response: str, tool_names: tuple[str, ...]) -> Action | Finish:
    """Accept only one bounded, exact, string-valued action or finish object."""
    _bounded_utf8(response, MAX_MODEL_RESPONSE_BYTES)
    try:
        value = json.loads(response, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        raise ModelResponseError("Invalid decision JSON") from None
    if not isinstance(value, dict):
        raise ModelResponseError("Decision must be an object")
    if value.get("type") == "action":
        if set(value) != {"type", "tool", "text"}:
            raise ModelResponseError("Invalid action fields")
        _bounded_utf8(value["tool"], MAX_TOOL_NAME_BYTES)
        _bounded_utf8(value["text"], MAX_DECISION_TEXT_BYTES)
        if value["tool"] not in tool_names:
            raise ModelResponseError("Tool is not registered")
        return Action(value["tool"], value["text"])
    if value.get("type") == "finish":
        if set(value) != {"type", "output"}:
            raise ModelResponseError("Invalid finish fields")
        _bounded_utf8(value["output"], MAX_DECISION_TEXT_BYTES)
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
