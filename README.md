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

See [product roadmap](docs/agent-roadmap.md) for architecture, boundaries and upcoming milestones. The earlier JSON inspection helper is retained as a potential tool adapter; it is not registered by default.

Contributions follow [AGENTS.md](AGENTS.md). AI-assisted changes are proposed on branches for human review.
