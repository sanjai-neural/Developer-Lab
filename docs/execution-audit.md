# Execution audit (opt-in)

The runtime can return an ordered, metadata-only diagnostic trace of each run.
It helps a host explain planning, permission decisions, safe retries and terminal
status without introducing a logging service or extra dependencies.

## Try it offline

```sh
python -m agent "normalize and count" "hello   world" --audit
```

The CLI adds an `audit_events` array only when requested. The existing JSON
fields still contain tool names, final output and a sanitized error; **the
entire CLI response is not a redacted log**. Export only the event array if
you want the metadata-only trace.

From Python, use the concrete `ToolRegistry` and enable auditing per run:

```python
import json
from dataclasses import asdict

from agent.core import run_agent
from agent.planner import local_registry, offline_planner

result = run_agent(
    "normalize and count", "hello   world",
    offline_planner, local_registry(), audit=True,
)
print(json.dumps([asdict(event) for event in result.audit_events], indent=2))
```

Without opt-in, `Result.audit_events` is an empty tuple and the CLI omits the
array. Each audited run has its own immutable tuple of frozen events. No
changes to the planner protocol or tool callback signatures are necessary.
A custom registry overriding `call` must support the internal audit argument
to use this feature; use the concrete registry for the supported path.

## Event fields

| Field | Meaning |
| --- | --- |
| `sequence` | One-based event index within this run. |
| `decision` | Zero at run start; otherwise the one-based planner decision number. |
| `kind` | Fixed event category from `AuditKind`. |
| `tool_slot` | Zero-based registration position in this registry, or null. No tool names are recorded. |
| `attempt` | One-based tool attempt within a decision, or null. |
| `status` | Fixed runtime terminal status on `run_finished`; otherwise null. |

| Event kind | Interpretation |
| --- | --- |
| `run_started` | A validated run started. |
| `planner_requested` | Runtime requested a decision (a deadline can prevent invocation). |
| `action_selected`, `finish_selected` | Runtime received an action or a valid finish. |
| `tool_rejected` | Action's tool name/input type was invalid or tool was unknown. |
| `tool_selected` | An explicitly registered tool was selected. |
| `permission_requested` | Runtime requested the permission gate. |
| `permission_granted`, `permission_blocked` | Gate completed successfully or raised an error, including timeout. |
| `attempt_requested` | Runtime requested an attempt; a deadline may prevent the tool from starting. |
| `attempt_retry` | A transient failure was eligible for retry; this does not prove another invocation occurred. |
| `attempt_failed` | Attempt failed, timed out, returned an invalid result or exhausted retries. |
| `attempt_accepted` | Runtime accepted a string result within the cooperative deadline. |
| `run_finished` | Runtime returned its terminal status. |

A granted permission event does not independently authenticate a human
approver, and an accepted result is not proof of any external side effect.

## Privacy, bounds and limitations

- Events contain only fixed categories, numeric positions and terminal status.
  They never include goals, prompts, tool names, inputs, outputs, memories,
  approval payloads or exception messages. Event order and counts do reveal
  execution structure; keep them in the appropriate trust boundary.
- Auditing does not add clock reads, external writes or network access.
  Existing decision budgets, permission checks and cooperative deadlines remain
  in force. With at most 100 decisions and 3 attempts per decision, the runtime
  records at most 1,102 events per run.
- This is an in-memory diagnostic trace, not a durable or tamper-evident
  security log. Invalid invocations, interrupted processes or non-returning
  synchronous callbacks need not produce a trace. There are no timestamps,
  per-attempt durations, automatic log retention or external sinks.
- Only `audit_events` has the metadata-only guarantee. The rest of the result,
  including state, observations, memory and output, can contain sensitive
  content. A host that persists diagnostics must decide access and retention.
- The feature is disabled unless explicitly enabled for a run. Host automation
  can decide whether and how to consume the returned metadata.

## Verification

```sh
python -m unittest discover -s tests -p 'test_audit.py' -q
python -m unittest discover -s tests -q
```
