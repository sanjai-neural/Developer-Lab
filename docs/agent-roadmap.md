# AI automation agent roadmap

## Product objective
Convert a user goal into a small sequence of authorized tool calls, observe results, and report completion or a clear failure. Start offline; integrate real models and external services only when permission and evaluation boundaries are ready.

## Milestone 1: minimal agent core
- Immutable run state and typed Action/Finish decisions.
- Planner protocol separate from runtime; deterministic reference planner.
- Explicit registry of trusted, in-process text tools.
- Finite decision budget, unknown-tool rejection and structured failures.
- CLI and unit tests, including budget exhaustion and invalid decisions.

Data flow: CLI → planner → decision → allowlisted tool → observation → planner or finish. The engine owns the decision budget; the planner cannot change it. At milestone 1, the bound counted decisions, not wall time. Tools and planners were trusted synchronous Python functions without a sandbox or timeout. Never register untrusted code or tools that can modify files or contact external services in this milestone.

## Milestone 2: model adapter and structured decisions
- A provider-neutral `ModelAdapter` protocol receives an immutable request containing the current state and registered tool names.
- `ModelPlanner` validates exact JSON Action/Finish schemas before passing decisions to the same bounded runtime.
- A deterministic, per-run scripted adapter exercises the model path offline. The reference CLI remains available unchanged.
- No live provider, external tools or network access is enabled. Connecting a remote model requires explicit review of what input and observations are sent. Model outputs are not trusted as permissions or evidence of success.

## Milestone 3: tool permissions and human approval boundary
- Tools are denied by default; trusted registration may explicitly classify a tool as read-only or approval-required.
- The registry checks permissions before every invocation, including calls from a model or direct Python callers.
- Approval-required calls receive an exact immutable request via a trusted host callback; missing, declined, malformed or failing approvals stop safely. Approval is never cached.
- No external tools are shipped. Approval is a synchronous integration boundary, not an authenticated UI, persistent approval queue or sandbox. No automatic resume is supported yet.

## Milestone 4: validated sequential planning
- Trusted callers can construct immutable linear plans with 1–99 known tool names and calculate the required decision budget.
- Every tool name is checked before execution, and each subsequent decision validates the observation history against the expected plan prefix.
- The built-in CLI goals now use the same sequential planning engine and one shared goal catalog.
- The same runtime still enforces the actual budget and permissions. No generated plans, branches, retries, or persistent resume are introduced.

## Milestone 5: cooperative execution deadlines and bounded retries
- A monotonic run deadline caps the per-call deadline; tool calls include the approval check. The CLI exposes both limits.
- Before/after checks stop a run on expiration, never start a tool after a late approval, and do not treat a late return as a successful observation.
- Retries are opt-in for explicitly retry-safe, read-only tools that raise a typed transient error. Cap attempts at three, share the call deadline and forbid retries of approval-required calls, timeouts and permanent errors.
- Trusted synchronous code is not interrupted or sandboxed; a timeout may occur only after a function returns. No external tools are added. Immediate retries do not implement remote backoff.

## Milestone 6: bounded short-term memory
- A host-owned, volatile store provides bounded key/value records, deterministic eviction, explicit deletion and immutable snapshots.
- The runtime accepts only explicitly supplied immutable snapshots, carries them through every planner decision, and defaults to empty memory. Model requests may contain the supplied context; memory is never authority or write access.
- Separate instances do not share data; no automatic capture or disk/network storage is active.
- Persistent scoped retention and deletion are covered by the following milestone.

## Milestone 7: optional SQLite persistent memory
- A trusted host explicitly selects a local database and scope. Store operations use parameterized SQL and transactions, with capacity eviction and persisted per-write expiry.
- Reopen across process boundaries using the existing memory snapshot interface. Default retention is 24 hours; snapshot/put remove expired records, and explicit purge/delete/clear are scoped.
- No automatic persistence, model writes, credentials, background worker, encryption, or authenticated tenant boundary. Idle scopes require host cleanup and database files must be protected locally.

## Milestone 8: named data-flow workflows
- Immutable host-defined steps with unique IDs reference the initial input or named earlier outputs. Multi-source joins serialize a JSON object of string values; single-source inputs remain raw strings.
- Validate all tools and dependencies before the first call. Declared order rules out cycles and forward references; every step must contribute to the final result. Cap the graph at 99 steps plus Finish.
- A reusable planner maps observations to step IDs by position and checks the observed tool prefix. The existing runtime remains responsible for permissions, approval, deadlines, safe retries and decision budgets.
- Execution is serial and stops on failure. No dynamic workflow generation, data evaluation, persistence, parallelism, scheduling or external tools are introduced.

## Next milestones (proposed, not implemented)
1. Strict cancellation and transport timeouts before external integration.
2. Task scheduling, audit logs and observability; avoid logging credentials.
3. Safe integrations with narrow scopes, realistic workflows and evaluation of success, failures and permissions.

Every milestone should be independently testable without paid credentials. No external actions are enabled by default. Record known limitations honestly and review changes before merging.
