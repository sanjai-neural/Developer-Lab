"""Reproducible offline runtime benchmarks; no timing thresholds or external I/O."""
import argparse
from dataclasses import dataclass
import json
from platform import python_implementation, python_version
from statistics import median
import sys
from time import perf_counter_ns
import tracemalloc

from agent.core import Result, Status, Tool, ToolRegistry, run_agent
from agent.memory import InMemoryStore, MemorySnapshot
from agent.permissions import ToolPermission
from agent.planning import SequentialPlanner


class BenchmarkError(RuntimeError):
    """A benchmark cannot produce a valid measurement."""


@dataclass(frozen=True)
class _Workload:
    actions: int
    text_chars: int
    memory_entries: int


# Fixed workloads separate ordinary dispatch, decision scaling and retained
# observation allocations. All data are synthetic ASCII; no user data are read.
_WORKLOADS = {
    "small": _Workload(2, 64, 0),
    "decision-limit": _Workload(99, 64, 0),
    "large-context": _Workload(99, 65536, 128),
}
_GOAL = "offline runtime benchmark"
_TOOL = "advance_fixture"


def _advance(text: str) -> str:
    # Keep the payload size stable while creating a fresh observation.
    return str((int(text[0]) + 1) % 10) + text[1:]


def _prepare(workload: _Workload):
    store = InMemoryStore(128)
    for index in range(workload.memory_entries):
        store.put(f"entry-{index}", f"{index:03d}" + "m" * 4093)
    memory = store.snapshot()
    payload = "0" + "x" * (workload.text_chars - 1)
    registry = ToolRegistry((Tool(_TOOL, _advance, ToolPermission.READ_ONLY),))
    planner = SequentialPlanner(_GOAL, (_TOOL,) * workload.actions, registry)

    def execute() -> Result:
        return run_agent(_GOAL, payload, planner, registry,
                         max_steps=workload.actions + 1, memory=memory)

    return execute, payload, memory


def _verify(result: Result, workload: _Workload, payload: str,
            memory: MemorySnapshot) -> None:
    if (result.status is not Status.COMPLETED
            or result.state.memory != memory
            or len(result.state.observations) != workload.actions
            or result.output != str(workload.actions % 10) + payload[1:]):
        raise BenchmarkError("Benchmark workload did not complete correctly")
    for index, observation in enumerate(result.state.observations, 1):
        if (observation.tool != _TOOL
                or observation.output != str(index % 10) + payload[1:]):
            raise BenchmarkError("Benchmark observation did not match the workload")


def run_benchmark(scenario: str, *, samples: int = 10) -> dict:
    """Measure a fixed workload, validating every warmup, timed and traced run."""
    if type(samples) is not int or not 1 <= samples <= 30:
        raise ValueError("Samples must be an integer from 1 to 30")
    if type(scenario) is not str or scenario not in _WORKLOADS:
        raise ValueError("Unknown benchmark scenario")
    # Do not reset or stop tracing owned by a caller.
    if tracemalloc.is_tracing():
        raise BenchmarkError("Benchmark requires its own allocation trace")

    workload = _WORKLOADS[scenario]
    execute, payload, memory = _prepare(workload)
    _verify(execute(), workload, payload, memory)  # one unmeasured warmup
    durations = []
    for _ in range(samples):
        begin = perf_counter_ns()
        result = execute()
        elapsed = perf_counter_ns() - begin
        _verify(result, workload, payload, memory)
        durations.append(elapsed / 1_000_000)
        del result  # Do not retain a previous run during the next measurement.

    tracemalloc.start()
    try:
        result = execute()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    _verify(result, workload, payload, memory)

    return {
        "scenario": scenario,
        "samples": samples,
        "actions": workload.actions,
        "decisions": workload.actions + 1,
        "input_chars": workload.text_chars,
        "memory_entries": workload.memory_entries,
        "latency_ms": {"min": min(durations), "median": median(durations),
                       "max": max(durations)},
        "peak_traced_bytes": peak,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("all", *_WORKLOADS), default="all")
    parser.add_argument("--samples", type=int, choices=range(1, 31), default=10,
                        metavar="1..30")
    args = parser.parse_args(argv)
    scenarios = tuple(_WORKLOADS) if args.scenario == "all" else (args.scenario,)
    try:
        reports = [run_benchmark(name, samples=args.samples) for name in scenarios]
    except BenchmarkError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps({
        "python_version": python_version(),
        "python_implementation": python_implementation(),
        "workloads": reports,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
