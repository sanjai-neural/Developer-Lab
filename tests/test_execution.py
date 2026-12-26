import contextlib
import io
import unittest

from agent.__main__ import main
from agent.core import Action, Finish, Observation, Status, Tool, ToolRegistry, run_agent
from agent.execution import Deadline, ExecutionDeadlineError, ExecutionPolicy, TransientToolError
from agent.permissions import ToolPermission
from agent.planner import local_registry


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class DeadlineTests(unittest.TestCase):
    def test_policy_rejects_invalid_durations(self):
        for value in (0, -1, True, "5", float("nan"), float("inf"), 3601):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ExecutionPolicy(run_timeout_seconds=value)
                with self.assertRaises(ValueError):
                    ExecutionPolicy(tool_timeout_seconds=value)

    def test_planner_overrun_does_not_execute_tool(self):
        clock = FakeClock()
        calls = []
        registry = ToolRegistry((Tool("demo", lambda text: calls.append(text) or text, ToolPermission.READ_ONLY),))
        def planner(state):
            clock.advance(3)
            return Action("demo", "x")
        result = run_agent("test", "", planner, registry, policy=ExecutionPolicy(2, 1), clock=clock)
        self.assertEqual(result.status, Status.TIMED_OUT)
        self.assertEqual(result.state.observations, ())
        self.assertEqual(calls, [])

    def test_late_finish_is_not_success(self):
        clock = FakeClock()
        def planner(state):
            clock.advance(2)
            return Finish("late")
        result = run_agent("test", "", planner, local_registry(), policy=ExecutionPolicy(2, 1), clock=clock)
        self.assertEqual(result.status, Status.TIMED_OUT)
        self.assertIsNone(result.output)

    def test_tool_overrun_discards_late_result_and_stops(self):
        clock = FakeClock()
        calls = []
        def slow(text):
            calls.append(text)
            clock.advance(2)
            return "late output"
        registry = ToolRegistry((Tool("demo", slow, ToolPermission.READ_ONLY),))
        result = run_agent("test", "", lambda state: Action("demo", "x"), registry,
                           policy=ExecutionPolicy(10, 1), clock=clock)
        self.assertEqual(result.status, Status.TIMED_OUT)
        self.assertEqual(result.state.observations, ())
        self.assertEqual(calls, ["x"])
        self.assertNotIn("late output", result.error)

    def test_global_deadline_caps_tool_deadline(self):
        clock = FakeClock()
        def slow(text):
            clock.advance(2)
            return text
        registry = ToolRegistry((Tool("demo", slow, ToolPermission.READ_ONLY),))
        result = run_agent("test", "", lambda state: Action("demo", "x"), registry,
                           policy=ExecutionPolicy(1, 10), clock=clock)
        self.assertEqual(result.status, Status.TIMED_OUT)

    def test_late_approval_never_starts_tool(self):
        clock = FakeClock()
        calls = []
        def approve(request):
            clock.advance(2)
            return True
        registry = ToolRegistry((Tool("demo", lambda text: calls.append(text) or text,
                                      ToolPermission.APPROVAL_REQUIRED),), approval=approve)
        result = run_agent("test", "", lambda state: Action("demo", "x"), registry,
                           policy=ExecutionPolicy(10, 1), clock=clock)
        self.assertEqual(result.status, Status.TIMED_OUT)
        self.assertEqual(calls, [])

    def test_earlier_observation_preserved_when_next_call_times_out(self):
        clock = FakeClock()
        calls = []
        def tool(text):
            calls.append(text)
            clock.advance(1)
            return text.upper()
        registry = ToolRegistry((Tool("demo", tool, ToolPermission.READ_ONLY),))
        result = run_agent("test", "", lambda state: Action("demo", "x"), registry,
                           policy=ExecutionPolicy(2, 1.5), clock=clock)
        self.assertEqual(result.status, Status.TIMED_OUT)
        self.assertEqual(result.state.observations, (Observation("demo", "X"),))
        self.assertEqual(len(calls), 2)

    def test_exception_after_deadline_remains_timeout(self):
        clock = FakeClock()
        def broken(text):
            clock.advance(2)
            raise RuntimeError("private detail")
        registry = ToolRegistry((Tool("demo", broken, ToolPermission.READ_ONLY),))
        result = run_agent("test", "", lambda state: Action("demo", "x"), registry,
                           policy=ExecutionPolicy(10, 1), clock=clock)
        self.assertEqual(result.status, Status.TIMED_OUT)
        self.assertEqual(result.error, "Execution deadline reached")

    def test_direct_registry_call_honors_passed_deadline(self):
        clock = FakeClock()
        deadline = Deadline.after(1, clock)
        clock.advance(1)
        calls = []
        registry = ToolRegistry((Tool("demo", lambda text: calls.append(text) or text, ToolPermission.READ_ONLY),))
        with self.assertRaises(ExecutionDeadlineError):
            registry.call(Action("demo", "x"), deadline=deadline)
        self.assertEqual(calls, [])

    def test_cli_rejects_invalid_timeout(self):
        for flag in ("--timeout", "--tool-timeout"):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                main(["count words", "x", flag, "nan"])
            self.assertEqual(caught.exception.code, 2)

    def test_deadline_allows_normal_completion(self):
        clock = FakeClock()
        def planner(state):
            clock.advance(0.25)
            return Finish("done")
        result = run_agent("test", "", planner, local_registry(), policy=ExecutionPolicy(1, 1), clock=clock)
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(result.output, "done")


class RetryTests(unittest.TestCase):
    def run_tool(self, tool, policy, clock=None, approval=None):
        registry = ToolRegistry((tool,), approval=approval)
        def planner(state):
            return Finish(state.observations[-1].output) if state.observations else Action("demo", "x")
        return run_agent("test", "", planner, registry, policy=policy, max_steps=2,
                         clock=clock or FakeClock())

    def test_retry_requires_explicit_policy_and_tool_opt_in(self):
        for retry_safe, attempts in ((False, 3), (True, 1)):
            calls = []
            def broken(text):
                calls.append(text)
                raise TransientToolError("private error")
            result = self.run_tool(Tool("demo", broken, ToolPermission.READ_ONLY, retry_safe),
                                   ExecutionPolicy(max_attempts=attempts))
            self.assertEqual(result.status, Status.FAILED)
            self.assertEqual(calls, ["x"])
            self.assertNotIn("private error", result.error)

    def test_transient_retry_succeeds_without_extra_planner_decision(self):
        calls = []
        def flaky(text):
            calls.append(text)
            if len(calls) == 1:
                raise TransientToolError("temporary")
            return "success"
        result = self.run_tool(Tool("demo", flaky, ToolPermission.READ_ONLY, True),
                               ExecutionPolicy(max_attempts=2))
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(result.output, "success")
        self.assertEqual(calls, ["x", "x"])
        self.assertEqual(result.state.observations, (Observation("demo", "success"),))

    def test_max_attempts_includes_initial_invocation(self):
        calls = []
        def broken(text):
            calls.append(text)
            raise TransientToolError("temporary")
        result = self.run_tool(Tool("demo", broken, ToolPermission.READ_ONLY, True),
                               ExecutionPolicy(max_attempts=3))
        self.assertEqual(result.status, Status.FAILED)
        self.assertEqual(result.error, "Execution failed: TransientToolError")
        self.assertEqual(len(calls), 3)
        self.assertEqual(result.state.observations, ())

    def test_retry_never_resets_call_deadline(self):
        calls = []
        clock = FakeClock()
        def broken(text):
            calls.append(text)
            clock.advance(0.6)
            raise TransientToolError("temporary")
        result = self.run_tool(Tool("demo", broken, ToolPermission.READ_ONLY, True),
                               ExecutionPolicy(10, 1, 3), clock)
        self.assertEqual(result.status, Status.TIMED_OUT)
        self.assertEqual(len(calls), 2)

    def test_ordinary_errors_and_bad_outputs_are_not_retried(self):
        for bad_output in (True, False):
            calls = []
            def broken(text):
                calls.append(text)
                if bad_output:
                    return 42
                raise RuntimeError("permanent")
            result = self.run_tool(Tool("demo", broken, ToolPermission.READ_ONLY, True),
                                   ExecutionPolicy(max_attempts=3))
            self.assertEqual(result.status, Status.FAILED)
            self.assertEqual(len(calls), 1)

    def test_approval_required_tool_never_retries_even_if_approved(self):
        calls = []
        approvals = []
        def broken(text):
            calls.append(text)
            raise TransientToolError("temporary")
        def approve(request):
            approvals.append(request)
            return True
        result = self.run_tool(Tool("demo", broken, ToolPermission.APPROVAL_REQUIRED),
                               ExecutionPolicy(max_attempts=3), approval=approve)
        self.assertEqual(result.status, Status.FAILED)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(approvals), 1)

    def test_retry_safe_requires_read_only_and_boolean(self):
        for permission, retry_safe in ((ToolPermission.DENY, True), (ToolPermission.APPROVAL_REQUIRED, True),
                                       (ToolPermission.READ_ONLY, 1)):
            with self.subTest(permission=permission, retry_safe=retry_safe), self.assertRaises(ValueError):
                ToolRegistry((Tool("demo", str, permission, retry_safe),))

    def test_invalid_attempt_budget(self):
        for value in (0, 4, True, 1.5, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ExecutionPolicy(max_attempts=value)
