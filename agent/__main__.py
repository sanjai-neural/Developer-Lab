"""Run the offline agent with JSON output."""
import argparse
import json

from agent.core import Status, run_agent
from agent.planner import local_registry, offline_planner


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goal", choices=("count words", "normalize text", "normalize and count"))
    parser.add_argument("text")
    parser.add_argument("--max-steps", type=int, choices=range(1, 101), default=5, metavar="1..100")
    args = parser.parse_args(argv)
    result = run_agent(args.goal, args.text, offline_planner, local_registry(), max_steps=args.max_steps)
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
