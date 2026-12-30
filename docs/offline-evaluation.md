# Milestone 13 — Offline evaluation harness

Before connecting a live model or service, measure whether the agent returns
the expected outcome **and** follows the expected tool and approval path.
The evaluation harness runs the existing runtime against host-defined,
repeatable fixtures. It does not replace unit tests or the permission gate.

## Run the reference evaluation

From the repository root (Python 3.12, no additional dependencies):

```sh
python -m agent.eval_suite
```

The bundled ten synthetic cases cover all six runtime statuses: normal
completion, malformed and unregistered model responses, default-deny,
missing/declined/granted approval, safe retries, budget exhaustion and a
late tool result. The command prints a JSON report and exits 0 only when all
cases pass. Expected failure or denial is a passing case only if the exact
expected status, output and traces match.

## Define a new evaluation

Each case has a nonconfidential identifier, goal, input, expected behavior,
decision budget, execution policy and a factory that provides fresh trusted
fixtures. The harness builds an instrumented registry and passes it into the
fixture's planner builder; the normal runtime is then responsible for
permissions, deadlines and retries.

```python
from agent.core import Status, Tool
from agent.evaluation import EvalCase, Expected, Fixture, evaluate
from agent.permissions import ToolPermission
from agent.planning import SequentialPlanner

def fixture():
    tools = (Tool("count", lambda text: str(len(text.split())),
                  ToolPermission.READ_ONLY),)
    return Fixture(
        tools,
        lambda registry: SequentialPlanner("note report", ("count",), registry),
    )

case = EvalCase(
    "note-count", "note report", "review the report",
    fixture, Expected(Status.COMPLETED, "3",
                      observations=("count",), invocations=("count",)),
    max_steps=2,
)
report = evaluate((case,))
assert report.passed
assert report.passed_count == 1
print(report.summary())
```

The complete suite is validated before any factory is called: a tuple of
1–100 cases with unique IDs. Each case's factory is invoked once, in order.
Factories should allocate fresh tools, planners, models, approval test doubles,
memory snapshots and clocks as appropriate. Do not share state across cases.

## How evaluation is scored

The evaluator compares the following independently:

| Check | Exact expectation |
| --- | --- |
| `status` | Terminal runtime status (including expected failure/denial). |
| `output` | Exact final text for completion, or no output otherwise. |
| `observations` | Ordered tool names of accepted runtime observations. |
| `invocations` | Ordered registered tool callback invocations, including failures and retries. |
| `approvals` | Ordered tool names for invoked approval callbacks, including declines. |

The last two are measured inside thin wrappers that preserve each tool's
permission and retry flags and forward the original arguments. Missing
approval still means no callback exists; the harness never supplies an
automatic approval. This catches false positives where a planner returns a
correct-looking answer without running the required tool, or a tool runs
and raises a denial error rather than being stopped at the permission gate.
A late tool result may be invoked but not accepted as an observation.

All expected trace tuples default to empty; supply the full expected order.
A case passes only when every check matches. Setup or uncaught runtime errors
are separately reported as `setup_error` or `run_error`, never as a passing
expected runtime failure. A fixture planner builder must configure rather
than invoke tools; observed setup invocations/approvals fail the case.
Trace recording is capped at 300 tool invocations and 100 approval callbacks
per case; overflow fails the case even if a trusted callback catches the
exception. Ordinary case failure does not prevent the remaining cases from
running.

The report includes case IDs, actual terminal status, failed check names,
and observation/invocation/approval counts. It does not include fixture
payloads, tool names, final text, memory or exception messages. Use synthetic
case IDs and fixtures containing no sensitive data. The summary is not a
general-purpose redaction system for arbitrary callback logs or other state.

## Limits and extension points

- Only trusted offline host code should be used as fixtures. This harness is
  not a sandbox or network blocker for arbitrary Python callbacks, and the
  wrapper cannot monitor direct calls to unwrapped tools or external actions.
  Do not connect real credentials, external tools or services for evaluation.
- Trace comparisons are about callback invocations and accepted observation
  names, not proof of actions outside the process, human identity, exact
  intermediate output or approval payload correctness. Test those semantics
  inside trusted test doubles if needed.
- Exact output comparison is deterministic, not a semantic quality judge.
  No elapsed-time metric, probabilistic model scoring, property-based
  testing, persistence, external report uploads or hard cancellation is
  introduced. Existing synchronous deadlines remain cooperative.
- The ordinary CLI and registry are unchanged. This is a separate command and
  API; it has no dependency on the proposed workflow, audit, scheduler or
  restricted integration modules.

## Verification

```sh
python -m unittest discover -s tests -p 'test_evaluation.py' -v
python -m unittest discover -s tests -q
python -m agent.eval_suite
```
