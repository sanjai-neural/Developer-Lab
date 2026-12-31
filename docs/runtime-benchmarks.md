# Offline agent runtime benchmarks

Use this optional command to measure the existing runtime's dispatch overhead
and retained-observation allocation behavior before integrating remote models
or services. It complements correctness tests; it does not judge model quality
or set a machine-dependent pass/fail timing threshold.

From the repository root (Python 3.11+, no extra dependencies or credentials):

```sh
python -m agent.benchmark --samples 10
python -m agent.benchmark --scenario large-context --samples 20
```

| Workload | Tool actions | Decisions including finish | Input characters | Memory entries |
| --- | ---: | ---: | ---: | ---: |
| small | 2 | 3 | 64 | 0 |
| decision-limit | 99 | 100 | 64 | 0 |
| large-context | 99 | 100 | 65,536 | 128 |

Every workload uses the real sequential planner, explicitly read-only registry,
permission checks, cooperative deadlines and bounded runtime. The tool changes a
single digit and returns the same-length synthetic ASCII payload each time.
The large-context workload supplies an explicit immutable memory snapshot with
128 entries of 4,096 characters each. No real input, files, sockets, credentials,
or user-specific system identifiers are read.

Each workload has one unmeasured warmup, 1–30 timed samples and a separate
allocation-traced run. Every run must complete with the correct final text,
observation sequence and memory snapshot; a failed workload does not produce
a report claiming success. The JSON output contains interpreter version and
implementation, workload dimensions, min/median/max latency in milliseconds
and peak traced Python allocation bytes.

Timing covers the runtime call, including planner decisions and tool execution,
but excludes fixture construction, correctness checking and allocation tracing.
The separate `tracemalloc` measurement excludes prebuilt fixture text, memory
and registry; it includes Python allocations during the run, not total process
RSS, native allocations, model weights or network buffers. Run in a fresh process
without another allocation tracer; the command does not take over an existing
trace.

For fair comparisons, run the same workload and sample count on the same
interpreter, hardware and machine load. Keep measurements separate from
correctness results. No fixed latency target is enforced by CI and no real
performance improvement is asserted solely from this benchmark. These are
synthetic offline results, not production throughput or live provider latency.

## Verification

```sh
python -m unittest discover -s tests -p 'test_benchmark.py' -v
python -m unittest discover -s tests -q
```
