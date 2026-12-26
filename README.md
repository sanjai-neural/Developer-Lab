# Developer-Lab — AI Automation Agent

An incremental Python agent project with explicit tool permissions, bounded execution and reproducible offline tests. The goal is a safe, extensible automation runtime, not a general-purpose chatbot.

## First milestone: offline agent core

Python 3.11+; no third-party dependencies or API credentials required.

```sh
python3 -m agent "normalize and count" "  hello   world  "
python3 -m unittest discover -s tests -v
```

The example runs two allowlisted text tools and returns JSON containing a final word count of 2. The reference planner recognizes only three explicit goals: `count words`, `normalize text`, and `normalize and count`. This milestone is deterministic; it does not yet use an LLM.

The loop consumes one decision per tool call or finish, stops when the configured decision budget is exhausted, and returns a structured result on failure. The bundled tools are local and side-effect-free.

## Model adapter (offline development)

The reference CLI remains deterministic. Python callers can instead inject a model
via `ModelAdapter.respond(request) -> str`; the runtime still owns the decision budget
and executes only tools in its registry. A scripted adapter lets you test integration
without downloading a model, accessing the network, or supplying credentials:

```python
from agent.core import run_agent
from agent.models import ModelPlanner, ScriptedModel
from agent.planner import local_registry

registry = local_registry()
model = ScriptedModel((
    '{"type":"action","tool":"word_count","text":"hello world"}',
    '{"type":"finish","output":"2"}',
))
result = run_agent("count words", "hello world", ModelPlanner(model, registry), registry)
assert result.output == "2"
```

Each response is exactly one JSON object: either `{"type":"action","tool":"name","text":"input"}`
or `{"type":"finish","output":"result"}`. Malformed responses, duplicate keys, extra
fields, non-string values and unregistered tools fail closed. A fresh scripted model
is needed for each independent run. Scripts simulate model responses; they do not
generate or verify answers.

No live provider is installed or enabled. The request contains user input and prior
tool output, so connecting a remote adapter requires explicit data-sharing decisions.
Adapters and registered tools are trusted synchronous code, not sandboxed; timeouts,
approval gates, and payload-size limits remain future work.

See [product roadmap](docs/agent-roadmap.md) for architecture, boundaries and upcoming milestones. The earlier JSON inspection helper is retained as a potential tool adapter; it is not registered by default.

Contributions follow [AGENTS.md](AGENTS.md). AI-assisted changes are proposed on branches for human review.
