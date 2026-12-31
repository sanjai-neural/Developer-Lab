import contextlib
import io
import json
import tracemalloc
import unittest
from unittest.mock import patch

from agent import benchmark
from agent.core import Result, State, Status


class BenchmarkTests(unittest.TestCase):
    def test_each_scenario_completes_with_expected_shape(self):
        expected = {
            "small": (2, 64, 0),
            "decision-limit": (99, 64, 0),
            "large-context": (99, 65536, 128),
        }
        for scenario, (actions, chars, entries) in expected.items():
            with self.subTest(scenario=scenario):
                report = benchmark.run_benchmark(scenario, samples=2)
                self.assertEqual(report["scenario"], scenario)
                self.assertEqual(report["samples"], 2)
                self.assertEqual(report["actions"], actions)
                self.assertEqual(report["decisions"], actions + 1)
                self.assertEqual(report["input_chars"], chars)
                self.assertEqual(report["memory_entries"], entries)
                times = report["latency_ms"]
                self.assertLessEqual(0, times["min"])
                self.assertLessEqual(times["min"], times["median"])
                self.assertLessEqual(times["median"], times["max"])
                self.assertGreaterEqual(report["peak_traced_bytes"], 0)

    def test_warmup_samples_and_trace_each_execute(self):
        with patch.object(benchmark, "run_agent", wraps=benchmark.run_agent) as run:
            benchmark.run_benchmark("small", samples=3)
        self.assertEqual(run.call_count, 5)

    def test_failed_workload_never_produces_metrics(self):
        failure = Result(Status.FAILED, State("demo", ""), error="private detail")
        with patch.object(benchmark, "run_agent", return_value=failure):
            with self.assertRaisesRegex(benchmark.BenchmarkError, "did not complete correctly"):
                benchmark.run_benchmark("small", samples=1)

    def test_incorrect_observation_never_produces_metrics(self):
        # Even if the final output is unchanged, corrupting an intermediate
        # observation must fail the benchmark's correctness check.
        from dataclasses import replace
        from agent.core import Observation
        original = benchmark.run_agent

        def corrupt(*args, **kwargs):
            result = original(*args, **kwargs)
            observations = (Observation("wrong", "data"), *result.state.observations[1:])
            return replace(result, state=replace(result.state, observations=observations))

        with patch.object(benchmark, "run_agent", side_effect=corrupt):
            with self.assertRaisesRegex(benchmark.BenchmarkError, "observation"):
                benchmark.run_benchmark("small", samples=1)

    def test_tracing_is_stopped_after_failed_measurement(self):
        original = benchmark.run_agent
        calls = 0

        def fail_traced(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 3:
                self.assertTrue(tracemalloc.is_tracing())
                raise RuntimeError("simulated callback failure")
            return original(*args, **kwargs)

        with patch.object(benchmark, "run_agent", side_effect=fail_traced):
            with self.assertRaises(RuntimeError):
                benchmark.run_benchmark("small", samples=1)
        self.assertFalse(tracemalloc.is_tracing())

    def test_external_trace_is_not_modified(self):
        tracemalloc.start()
        try:
            with self.assertRaises(benchmark.BenchmarkError):
                benchmark.run_benchmark("small", samples=1)
            self.assertTrue(tracemalloc.is_tracing())
        finally:
            tracemalloc.stop()

    def test_invalid_configuration(self):
        for samples in (0, 31, True, 1.5):
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                benchmark.run_benchmark("small", samples=samples)
        with self.assertRaises(ValueError):
            benchmark.run_benchmark("missing")

    def test_cli_json_and_failure_exit_code(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(benchmark.main(["--scenario", "small", "--samples", "1"]), 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual(len(report["workloads"]), 1)
        self.assertEqual(report["workloads"][0]["scenario"], "small")
        stderr = io.StringIO()
        with patch.object(benchmark, "run_benchmark",
                          side_effect=benchmark.BenchmarkError("bad workload")):
            with contextlib.redirect_stderr(stderr):
                self.assertEqual(benchmark.main(["--scenario", "small"]), 1)
        self.assertEqual(stderr.getvalue().strip(), "bad workload")
