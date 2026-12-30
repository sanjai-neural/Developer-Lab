# Milestone 14 — Bounded specialist coordination

A host can divide a job among specialists without giving one planner every
tool. A specialist has its own explicit goal, trusted planner, concrete tool
registry, and fixed decision allowance. The coordinator runs a host-defined
serial plan; only an accepted final text result becomes the next specialist's
input.

This differs from a named workflow inside one planner: the unit of handoff is
an entire independent runtime invocation, with its own permissions, state
and goal. No pending workflow or audit module is required.

## Offline example: prepare and measure a note

```python
from agent.core import Status, Tool, ToolRegistry
from agent.permissions import ToolPermission
from agent.planning import SequentialPlanner
from agent.specialists import SpecialistStage, run_specialists

prepare_tools = ToolRegistry((
    Tool("normalize", lambda text: " ".join(text.split()), ToolPermission.READ_ONLY),
))
measure_tools = ToolRegistry((
    Tool("word_count", lambda text: str(len(text.split())), ToolPermission.READ_ONLY),
))
prepare = SpecialistStage(
    "prepare", "prepare note",
    SequentialPlanner("prepare note", ("normalize",), prepare_tools),
    prepare_tools, max_steps=2,
)
measure = SpecialistStage(
    "measure", "count note",
    SequentialPlanner("count note", ("word_count",), measure_tools),
    measure_tools, max_steps=2,
)
result = run_specialists((prepare, measure), "  review   the report  ")
assert result.status is Status.COMPLETED
assert result.output == "3"
print(result.output)
```

The same interface supports the existing structured model planner, including
a fresh scripted adapter per run. Build each planner against its own registry,
not against the union of available tools. The runtime still rechecks every
proposed action against the registry of the current specialist.

## Constraints and failure behavior

- A trusted host supplies an immutable ordered tuple of 1–16 stages. Each ID
  is a unique ASCII identifier of 1–64 characters, with a leading letter.
  Registries must be distinct concrete instances. All structural constraints
  are validated before the first run. Select only the tools needed at that
  stage; separate instances do not make overlapping capabilities safe.
- Each stage begins with fresh runtime state, empty observations and empty
  memory, and the exact previous final output as input (or the original input
  for the first stage). Goals, plans, registry references and approval
  callbacks are not obtained from handoff text. Empty output is valid.
- The sum of configured stage decision allowances must not exceed 100.
  Finishing consumes one decision as usual. Unused decisions are not
  transferred. The existing per-call approval and safe retry rules apply;
  at most three attempts for eligible read-only tools.
- A single monotonic deadline bounds the entire coordination. The guarded
  clock is passed into each child runtime, so a later specialist cannot
  reset the global time budget. Per-tool timeouts also apply. Late approval
  or tool results are rejected under the existing runtime rules, and the
  coordinator checks the deadline again before accepting a handoff.
- Initial input and every returned text must fit a host-configured character
  limit (default 65,536 Unicode code points, maximum 1,048,576). Oversized
  input is rejected before starting; oversized output is rejected without
  forwarding or truncating it. This does not bound tool or planner memory
  allocations, intermediate observations or encoded byte sizes.
- Stop at the first noncompleted runtime or rejected handoff. There is no
  automatic retry of a specialist, rollback, continuation or reassignment.
  Partial work is never returned as successful final output.

`CoordinationResult.status` is the overall status, with final output only on
complete success. The ordered `stages` tuple contains attempted stage IDs,
terminal statuses and accepted observation counts. `output_accepted` indicates
whether the coordinator accepted that stage's completed text. A child can be
`completed` with `output_accepted=False` if its output is oversized or late.
If the shared deadline expires before a stage starts, that stage is omitted.
An exception escaping a child runtime is represented with a failure/timeout
status and zero known observations. Intermediate payloads and raw exception
messages are not retained in the coordination result.

## Safety boundary

The host defines the plan and is responsible for trusted independent planners,
registries, approval callbacks and clocks. The coordinator does not create
model adapters or enable network/file tools. There is no new tool that lets
a model invoke, select or recursively delegate to the coordinator. Trusted
Python callbacks can still share state or execute arbitrary code; this is
capability scoping at the registry boundary, not process isolation.

Handoff text remains untrusted data. It may contain instructions or sensitive
content, and a later planner may receive it via a model adapter. Do not use
confidential fixtures or remote adapters without separate data-handling review.
A prior specialist's approval does not authorize a later specialist's call.
Keep any approval test doubles scoped to synthetic offline examples.

The time limit is cooperative, not hard cancellation of blocked synchronous
code. There is no background execution, dynamic routing, parallelism,
persistent state, automatic recovery or live integration. Stateful planners
must be recreated by the host when starting a fresh coordination.

## Verification

```sh
python -m unittest discover -s tests -p 'test_specialists.py' -v
python -m unittest discover -s tests -q
```
