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

## Next milestones (proposed, not implemented)
1. Model adapter interface with deterministic test doubles and schema-validation tests.
2. Permission gate, policy classification and explicit human approval for consequential actions, before external tool integration.
3. Cancellable tool execution, deadlines and bounded retries; ensure retry safety.
4. Persistent scoped memory with retention and deletion controls.
5. Task scheduling, audit logs and observability; avoid logging credentials.
6. Safe integrations with narrow scopes, realistic workflows and evaluation of success, failures and permissions.

Every milestone should be independently testable without paid credentials. No external actions are enabled by default. Record known limitations honestly and review changes before merging.
