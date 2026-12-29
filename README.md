# Developer-Lab — AI Automation Agent

An incremental Python agent project with explicit tool permissions, bounded execution and reproducible offline tests. The goal is a safe, extensible automation runtime, not a general-purpose chatbot.

## First milestone: offline agent core

Python 3.11+; no third-party dependencies or API credentials required.

```sh
python3 -m agent "normalize and count" "  hello   world  "
python3 -m unittest discover -s tests -v
```

The example runs two allowlisted text tools and returns JSON containing a final word count of 2. The reference planner routes through validated sequential plans and recognizes only three explicit goals: `count words`, `normalize text`, and `normalize and count`. This milestone is deterministic; it does not yet use an LLM.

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

No live provider is installed or enabled. The request contains user input, prior
tool output, and any explicitly supplied memory, so connecting a remote adapter
requires explicit data-sharing decisions.
Adapters and registered tools are trusted synchronous code, not sandboxed; strict
cancellation and payload-size limits remain future work.

## Tool permissions and human approvals

Registration alone does not grant execution permission. Each tool has a declared
`ToolPermission`:

| Permission | Behavior |
| --- | --- |
| `DENY` (default) | Never executes, even if an approver is supplied. |
| `READ_ONLY` | Executes without a prompt; only for trusted, non-consequential local functions. |
| `APPROVAL_REQUIRED` | Requires an explicit `True` from a trusted caller-supplied approval callback for each exact call. |

The registry enforces this before invoking any tool, independently of the planner
or model. A missing callback stops the run with `approval_required`; refusal or
callback failure stops it with `permission_denied`. Approval-required calls are never automatically retried or resumed, and blanket
approvals are not implemented. For example, a harmless simulated tool
can demonstrate the approval boundary without modifying files or contacting a service:

```python
from agent.core import Action, Tool, ToolRegistry, run_agent
from agent.permissions import ToolPermission

registry = ToolRegistry((
    Tool("demo", lambda text: "simulation only", ToolPermission.APPROVAL_REQUIRED),
))
result = run_agent("test", "", lambda state: Action("demo", "example"), registry)
assert result.status.value == "approval_required"
```

A trusted host application may supply `ToolRegistry(..., approval=callback)`.
The callback receives an immutable `ApprovalRequest(tool, text)` and must obtain
the human's decision for that exact input; only the literal boolean `True` permits
execution. Treat the input as untrusted and potentially sensitive; don't send it
to a model or log it to get approval. The bundled CLI uses only local read-only
text tools. No real file writes, network, or external actions are bundled.
Classification and the callback are trusted configuration, not a sandbox or
proof of human identity. Existing custom tools must explicitly declare a permission.

## Validated sequential planning

Trusted Python callers can build a reusable plan of registered tool names, without
writing custom decision logic:

```python
from agent.core import run_agent
from agent.planner import local_registry
from agent.planning import SequentialPlanner

registry = local_registry()
planner = SequentialPlanner("clean text", ("normalize_text", "word_count"), registry)
result = run_agent("clean text", "  one   two ", planner, registry,
                   max_steps=planner.required_decisions)
assert result.output == "2"
```

Plans validate every tool name before execution and accept 1–99 ordered steps.
Each step consumes the previous output (or the initial input), and completion
consumes one additional decision. The planner refuses inconsistent goal or tool
history; it does not independently verify tool outputs. Use the same registry
for plan construction and execution. Validation does not grant permissions or
increase the runtime budget. This is a trusted, linear offline plan; see the
named workflow planner below for branching data dependencies. Model-generated
plans and persistent workflow execution remain future work.

## Execution deadlines

The runtime uses monotonic cooperative deadlines: 30 seconds per run and
10 seconds per tool call (including approval) by default. A tool's deadline
cannot extend the run deadline. The CLI accepts `--timeout` and `--tool-timeout`
in seconds; Python callers can supply `ExecutionPolicy`.

```sh
python3 -m agent "normalize and count" "a b" --timeout 5 --tool-timeout 2
```

The runtime checks before and after synchronous planner, approval and tool calls.
If a deadline is reached, it stops with `timed_out`, discards any late result,
and preserves earlier observations. A late approval cannot start a tool.
**This is not hard cancellation:** an already-running synchronous function can
continue until it returns (or hang indefinitely). A late tool may have performed
its own side effects, so a timeout is not proof that nothing happened.
No threads, subprocesses or background actions are started by the runtime.
Strict cancellation and transport-level timeouts are prerequisites for external
integrations.

### Safe retries

Retries are off by default. A trusted host may configure
`ExecutionPolicy(max_attempts=2)` (1–3 total attempts) and explicitly mark a
read-only tool `retry_safe=True`. Only a tool-raised `TransientToolError` is
eligible. All retries share the original call deadline and one planner decision;
no extra observation is produced for failed attempts. Approval-required tools,
timeouts, malformed outputs and other errors are never retried. Retry-safe
classification is trusted configuration for repeatable local functions, not a
proof of idempotence. Retries are immediate and do not implement remote rate-limit
backoff; do not use them for external services yet.

## Bounded session memory

A host can create one `InMemoryStore` per session, explicitly store small
key/value records, delete records, clear the store, and create immutable
`MemorySnapshot` copies. The default capacity is 32 entries (maximum 128);
keys are limited to 64 characters and values to 4096 characters. The least
recently written record is evicted when full. Updates refresh write order,
reads do not.

A host can optionally supply a snapshot to `run_agent(..., memory=snapshot)`.
The snapshot is read-only context in every planner decision, including model
requests. It stays fixed during the run; the live store is never handed to the
planner. The default is empty and no memory writes are exposed as model actions.

```python
from agent.core import Finish, run_agent
from agent.memory import InMemoryStore
from agent.planner import local_registry

store = InMemoryStore()
store.put("style", "brief")
result = run_agent("select style", "", lambda state: Finish(state.memory.get("style") or "default"),
                   local_registry(), memory=store.snapshot())
assert result.output == "brief"
```

Only provide memory that is appropriate for the selected planner or model. Context
is data, not authorization, and the model may repeat it in an output. The CLI
continues to start with empty memory; no automatic persistence is enabled.

Memory is volatile and never automatically captures user input or tool results.
It has no global store, disk persistence, authentication, or built-in concurrent
access protection. Use separate stores for separate sessions; previously handed-out
snapshots cannot be revoked by deleting a record from the store. Avoid storing
secrets or confidential data.

## Optional persistent memory

`SQLiteMemoryStore` implements the same host-owned memory interface using
Python's standard library. It is not enabled by the CLI or by default. Supply
a dedicated local database path in a private directory and a host-assigned
scope; each operation addresses only that scope. The database is created
only when the host explicitly constructs the store.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.core import Finish, run_agent
from agent.persistent_memory import SQLiteMemoryStore
from agent.planner import local_registry

with TemporaryDirectory() as directory:  # synthetic demonstration only
    path = Path(directory) / "memory.sqlite3"
    SQLiteMemoryStore(path, "demo").put("style", "brief")
    store = SQLiteMemoryStore(path, "demo")
    result = run_agent("choose style", "", lambda state: Finish(state.memory.get("style") or "default"),
                       local_registry(), memory=store.snapshot())
    assert result.output == "brief"
    store.clear()
```

The default capacity is 32 entries per scope (1–128), and the default write
retention is 24 hours (configurable from 1 second to 30 days). Each put
refreshes the record's expiration and write order. Reopening does not extend
existing expiry. Snapshot and put clean up expired records and enforce the
configured capacity; reopening with a smaller capacity can evict older records.
Delete removes a live key, clear removes the scope's records, and
`purge_expired()` explicitly removes expired rows in the current scope.
Expiry is evaluated using the host's wall clock. Idle scopes require host-driven
cleanup; there is no background service.

Scopes are logical namespaces, **not authentication or access control**. The host
must authorize scope and path selection and protect the plaintext database with
filesystem permissions, and use trusted local paths. Do not persist secrets or
confidential data. Deleting rows is not cryptographic erasure; journals, backups,
old snapshots and filesystem copies may still contain data. The repository ignores
common SQLite database filenames, but never commit real memory databases.

## Named data-flow workflows

A trusted Python host can define a reusable workflow using immutable named steps.
Unlike a sequential plan, a step may read the initial input or explicitly refer
to earlier step outputs, and a final reporting step can combine several results.
Input bindings are data only: no expression evaluation, dynamic imports, shell
commands or template expansion.

The following offline workflow normalizes a note, computes its word count and
uppercases the cleaned text on separate branches, then returns a JSON report:

```python
import json

from agent.core import Tool, ToolRegistry, run_agent
from agent.permissions import ToolPermission
from agent.workflows import WorkflowPlanner, WorkflowStep

def render_report(text: str) -> str:
    values = json.loads(text)
    return json.dumps({
        "normalized": values["clean"],
        "word_count": int(values["count"]),
        "uppercase": values["upper"],
    })

registry = ToolRegistry((
    Tool("normalize", lambda text: " ".join(text.split()), ToolPermission.READ_ONLY),
    Tool("word_count", lambda text: str(len(text.split())), ToolPermission.READ_ONLY),
    Tool("uppercase", str.upper, ToolPermission.READ_ONLY),
    Tool("report", render_report, ToolPermission.READ_ONLY),
))
workflow = WorkflowPlanner("note report", (
    WorkflowStep("clean", "normalize"),
    WorkflowStep("count", "word_count", ("clean",)),
    WorkflowStep("upper", "uppercase", ("clean",)),
    WorkflowStep("report", "report", ("clean", "count", "upper")),
), registry)
result = run_agent("note report", "  hello   world ", workflow, registry,
                   max_steps=workflow.required_decisions)
assert json.loads(result.output) == {
    "normalized": "hello world", "word_count": 2, "uppercase": "HELLO WORLD",
}
```

- A step ID is a case-sensitive ASCII identifier (1–64 characters, beginning
  with a letter, then letters, digits, underscore or hyphen). Tool names must
  already be registered. `$input` is reserved for the initial input.
- One source supplies its raw string. Multiple distinct sources supply a compact
  JSON object with source IDs as keys and string values, in declared source order.
- Declare steps in dependency order. Missing, forward and cyclic references,
  duplicate step IDs or sources, and steps unused by the final result are rejected
  before any tool call. A workflow needs 1–99 steps.
- The final step supplies the result; its `Finish` consumes one additional
  decision. Use the same registry for validation and execution. Runtime
  permissions, approvals, budgets, cooperative deadlines and safe retries
  are unchanged; a failed step stops the run and later steps do not execute.
- Plans can be reused for fresh runs with different input. Tool observations
  are associated with step IDs by position, after checking the tool history.
  They are not independent proof of the tool's output or a durable checkpoint.

This is a serial dependency graph, not a parallel scheduler or a persisted
execution engine. The Python API is explicit; the CLI goals remain unchanged.
No model-generated workflow, conditional branching, automatic resume, new
external actions or payload-size guarantees are introduced. A host must
choose trusted tools and data bindings, and treat tool outputs as potentially
sensitive data. Only the final result and existing observations are returned.

See [product roadmap](docs/agent-roadmap.md) for architecture, boundaries and upcoming milestones. The earlier JSON inspection helper is retained as a potential tool adapter; it is not registered by default.

Contributions follow [AGENTS.md](AGENTS.md). AI-assisted changes are proposed on branches for human review.
