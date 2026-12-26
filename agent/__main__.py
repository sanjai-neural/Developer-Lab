"""Run the offline agent with JSON output."""
import argparse
import json

from agent.core import Status, run_agent
from agent.execution import ExecutionPolicy
from agent.planner import OFFLINE_GOALS, local_registry, offline_planner


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goal", choices=OFFLINE_GOALS)
    parser.add_argument("text")
    parser.add_argument("--max-steps", type=int, choices=range(1, 101), default=5, metavar="1..100")
    parser.add_argument("--timeout", type=float, default=30.0, help="Cooperative run deadline in seconds")
    parser.add_argument("--tool-timeout", type=float, default=10.0, help="Cooperative per-call deadline in seconds")
    args = parser.parse_args(argv)
    try:
        policy = ExecutionPolicy(args.timeout, args.tool_timeout)
    except ValueError as exc:
        parser.error(str(exc))
    result = run_agent(args.goal, args.text, offline_planner, local_registry(), max_steps=args.max_steps,
                       policy=policy)
    # Report tool names and final output without dumping the full input or intermediate text.
    print(json.dumps({
        "status": result.status.value,
        "tools": [item.tool for item in result.state.observations],
        "output": result.output,
        "error": result.error,
    }, ensure_ascii=False))
    return 0 if result.status is Status.COMPLETED else 1


if __name__ == "__main__":
    raise SystemExit(main())
