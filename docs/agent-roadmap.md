# AI automation agent roadmap

## Product objective
Convert a user goal into a small sequence of authorized tool calls, observe results, and report completion or a clear failure. Start offline; integrate real models and external services only when permission and evaluation boundaries are ready.

## Milestone 1: minimal agent core
- Immutable run state and typed Action/Finish decisions.
- Planner protocol separate from runtime; deterministic reference planner.
- Explicit registry of trusted, in-process text tools.
- Finite decision budget, unknown-tool rejection and structured failures.
- CLI and unit tests, including budget exhaustion and invalid decisions.

Data flow: CLI → planner → decision → allowlisted tool → observation → planner or finish. The engine owns the decision budget; the planner cannot change it. The current bound counts decisions, not wall time. Tools and planners are trusted synchronous Python functions; there is no sandbox or timeout yet. Never register untrusted code or tools that can modify files or contact external services in this milestone.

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

## Next milestones (proposed, not implemented)
1. Cancellable tool execution, deadlines and bounded retries; ensure retry safety.
2. Persistent scoped memory with retention and deletion controls.
3. Task scheduling, audit logs and observability; avoid logging credentials.
4. Safe integrations with narrow scopes, realistic workflows and evaluation of success, failures and permissions.

Every milestone should be independently testable without paid credentials. No external actions are enabled by default. Record known limitations honestly and review changes before merging.
