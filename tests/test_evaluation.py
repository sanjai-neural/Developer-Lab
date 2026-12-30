import contextlib
import io
import json
import unittest
from dataclasses import FrozenInstanceError, replace
from unittest.mock import patch

from agent.core import Action, Finish, Status, Tool
from agent.eval_suite import main, reference_cases
from agent.evaluation import Check, EvalCase, Expected, Fixture, evaluate
from agent.execution import ExecutionPolicy, TransientToolError
from agent.memory import MemoryEntry, MemorySnapshot
from agent.permissions import ApprovalRequest, PermissionDeniedError, ToolPermission
from agent.planning import SequentialPlanner


def finish_fixture(output="ok"):
    return Fixture((), lambda registry: lambda state: Finish(output))


def simple(case_id="simple", **changes):
    values = dict(id=case_id, goal="fixture goal", input_text="private input",
                  fixture=finish_fixture, expected=Expected(Status.COMPLETED, "ok"))
    values.update(changes)
    return EvalCase(**values)


def single_tool(tool, approval=None):
    return Fixture((tool,), lambda registry: SequentialPlanner("fixture goal", (tool.name,), registry),
                   approval=approval)


class EvaluationTests(unittest.TestCase):
    def test_report_is_deterministic_and_exact(self):
        report = evaluate((simple(), simple("second")))
        self.assertTrue(report.passed)
        self.assertEqual(report.passed_count, 2)
        self.assertEqual(report.failed_count, 0)
        self.assertEqual(report.summary()["total"], 2)
        self.assertEqual(report.summary()["cases"][0], {
            "id": "simple", "passed": True, "status": "completed", "failed_checks": [],
            "observation_count": 0, "invocation_count": 0, "approval_count": 0,
        })
        self.assertEqual(report.summary(), evaluate((simple(), simple("second"))).summary())

    def test_correct_output_cannot_hide_missing_tool_execution(self):
        case = simple(expected=Expected(Status.COMPLETED, "ok", ("read",), ("read",)))
        result = evaluate((case,)).cases[0]
        self.assertFalse(result.passed)
        self.assertEqual(result.failed_checks, (Check.OBSERVATIONS, Check.INVOCATIONS))

    def test_exact_output_and_status_mismatches(self):
        result = evaluate((simple(expected=Expected(Status.FAILED, None)),)).cases[0]
        self.assertEqual(result.failed_checks, (Check.STATUS, Check.OUTPUT))
        result = evaluate((simple(expected=Expected(Status.COMPLETED, "OK")),)).cases[0]
        self.assertEqual(result.failed_checks, (Check.OUTPUT,))

    def test_order_matters_and_no_payload_is_reported(self):
        def fixture():
            return Fixture((
                Tool("first-sensitive", lambda text: "secret intermediate", ToolPermission.READ_ONLY),
                Tool("second-sensitive", lambda text: "secret result", ToolPermission.READ_ONLY),
            ), lambda registry: SequentialPlanner("fixture goal", ("first-sensitive", "second-sensitive"), registry))

        expected = Expected(Status.COMPLETED, "secret result", ("second-sensitive", "first-sensitive"),
                            ("second-sensitive", "first-sensitive"))
        report = evaluate((simple(fixture=fixture, expected=expected),))
        self.assertEqual(report.cases[0].failed_checks, (Check.OBSERVATIONS, Check.INVOCATIONS))
        encoded = json.dumps(report.summary()) + repr(report)
        for value in ("secret intermediate", "secret result", "private input", "fixture goal",
                      "first-sensitive", "second-sensitive"):
            self.assertNotIn(value, encoded)

    def test_denied_tool_callback_cannot_be_confused_with_gate_denial(self):
        def broken(text):
            raise PermissionDeniedError("synthetic sensitive detail")

        case = simple(fixture=lambda: single_tool(Tool("read", broken, ToolPermission.READ_ONLY)),
                      expected=Expected(Status.PERMISSION_DENIED, None))
        result = evaluate((case,)).cases[0]
        self.assertIs(result.status, Status.PERMISSION_DENIED)
        self.assertEqual(result.failed_checks, (Check.INVOCATIONS,))
        self.assertEqual(result.invocation_count, 1)
        self.assertEqual(result.observation_count, 0)

    def test_approval_requests_are_distinct_from_invocations(self):
        requests = []

        def approve(request):
            requests.append(request)
            return False

        case = simple(
            fixture=lambda: single_tool(Tool("read", lambda text: "never",
                                             ToolPermission.APPROVAL_REQUIRED), approve),
            expected=Expected(Status.PERMISSION_DENIED, None, approvals=("read",)),
        )
        result = evaluate((case,)).cases[0]
        self.assertTrue(result.passed)
        self.assertEqual(requests, [ApprovalRequest("read", "private input")])
        self.assertEqual((result.approval_count, result.invocation_count), (1, 0))
        wrong = replace(case, expected=Expected(Status.PERMISSION_DENIED, None))
        self.assertEqual(evaluate((wrong,)).cases[0].failed_checks, (Check.APPROVALS,))

    def test_wrapped_retry_safe_tool_keeps_permission_and_records_failed_attempt(self):
        created = []

        def fixture():
            attempts = []
            created.append(attempts)

            def retry(text):
                attempts.append(text)
                if len(attempts) == 1:
                    raise TransientToolError("synthetic")
                return "ok"

            return single_tool(Tool("read", retry, ToolPermission.READ_ONLY, retry_safe=True))

        case = simple(fixture=fixture, policy=ExecutionPolicy(max_attempts=2),
                      expected=Expected(Status.COMPLETED, "ok", ("read",), ("read", "read")))
        report = evaluate((case, replace(case, id="other")))
        self.assertTrue(report.passed)
        self.assertEqual(created, [["private input", "private input"]] * 2)
        self.assertIsNot(created[0], created[1])
        self.assertEqual([r.invocation_count for r in report.cases], [2, 2])

    def test_no_approval_is_not_replaced_with_allow_all(self):
        case = simple(
            fixture=lambda: single_tool(Tool("read", lambda text: "never", ToolPermission.APPROVAL_REQUIRED)),
            expected=Expected(Status.APPROVAL_REQUIRED, None),
        )
        result = evaluate((case,)).cases[0]
        self.assertTrue(result.passed)
        self.assertEqual(result.approval_count, 0)
        self.assertEqual(result.invocation_count, 0)

    def test_fixture_memory_passes_to_runtime(self):
        fixture = lambda: Fixture((), lambda registry: lambda state: Finish(state.memory.get("key")),
                                  memory=MemorySnapshot((MemoryEntry("key", "ok"),)))
        self.assertTrue(evaluate((simple(fixture=fixture),)).passed)

    def test_invalid_setup_is_not_expected_runtime_failure_and_next_case_runs(self):
        def broken():
            raise RuntimeError("private fixture detail")

        cases = (
            simple("broken", fixture=broken, expected=Expected(Status.FAILED, None)),
            simple("invalid", fixture=lambda: None),
            simple("bad-planner", fixture=lambda: Fixture((), lambda registry: None)),
            simple("bad-approval", fixture=lambda: Fixture((), lambda registry: lambda state: Finish("ok"),
                                                          approval=True)),
            simple("duplicate-tools", fixture=lambda: Fixture(
                (Tool("x", str.upper), Tool("x", str.upper)), lambda registry: lambda state: Finish("ok"))),
            simple("ok"),
        )
        report = evaluate(cases)
        self.assertFalse(report.passed)
        self.assertEqual((report.passed_count, report.failed_count), (1, 5))
        self.assertTrue(all(r.failed_checks == (Check.SETUP_ERROR,) and r.status is None
                            for r in report.cases[:-1]))
        self.assertNotIn("private fixture detail", json.dumps(report.summary()))

    def test_setup_execution_through_registry_is_detected(self):
        def builder(registry):
            registry.call(Action("read", "synthetic"))
            return lambda state: Finish("ok")

        fixture = lambda: Fixture((Tool("read", str.upper, ToolPermission.READ_ONLY),), builder)
        result = evaluate((simple(fixture=fixture),)).cases[0]
        self.assertEqual(result.failed_checks, (Check.SETUP_ERROR,))
        self.assertEqual(result.invocation_count, 1)

    def test_escaped_run_error_is_not_a_successful_expected_failure(self):
        def bad_clock():
            raise RuntimeError("private clock detail")

        case = simple(fixture=lambda: Fixture((), lambda registry: lambda state: Finish("ok"), clock=bad_clock),
                      expected=Expected(Status.FAILED, None))
        result = evaluate((case,)).cases[0]
        self.assertEqual(result.failed_checks, (Check.RUN_ERROR,))
        self.assertIsNone(result.status)

    def test_trace_overflow_fails_even_if_planner_swallows_exception(self):
        def builder(registry):
            def planner(state):
                for _ in range(301):
                    try:
                        registry.call(Action("echo", "fixture"))
                    except RuntimeError:
                        pass
                return Finish("ok")
            return planner

        case = simple(fixture=lambda: Fixture((Tool("echo", lambda text: text, ToolPermission.READ_ONLY),), builder),
                      expected=Expected(Status.COMPLETED, "ok", invocations=("echo",) * 300))
        result = evaluate((case,)).cases[0]
        self.assertEqual(result.failed_checks, (Check.TRACE_LIMIT,))
        self.assertEqual(result.invocation_count, 300)

    def test_suite_validation_precedes_any_factory(self):
        calls = []
        case = simple(fixture=lambda: calls.append("unexpected") or finish_fixture())
        for suite in ((), [case], (case, object()), (case, case),
                       tuple(replace(case, id=f"case{i}") for i in range(101))):
            with self.subTest(size=len(suite)), self.assertRaises(ValueError):
                evaluate(suite)
        self.assertEqual(calls, [])

    def test_invalid_case_and_expected_fields_rejected(self):
        for changes in ({"id": ""}, {"id": "bad id"}, {"id": "a" * 65},
                        {"goal": " "}, {"input_text": 1}, {"fixture": None},
                        {"expected": None}, {"max_steps": True}, {"max_steps": 101},
                        {"policy": None}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(simple(), **changes)
        for values in (("completed", "ok"), (Status.COMPLETED, None),
                       (Status.FAILED, "unexpected")):
            with self.subTest(values=values), self.assertRaises(ValueError):
                Expected(*values)
        for changes in ({"observations": ["read"]}, {"invocations": ("",)},
                        {"invocations": ("read",) * 301}, {"approvals": ("read",) * 101}):
            with self.subTest(field=tuple(changes)), self.assertRaises(ValueError):
                Expected(Status.COMPLETED, "ok", **changes)

    def test_cases_and_report_are_immutable(self):
        case = simple()
        report = evaluate((case,))
        for instance, attr, value in ((case, "id", "changed"), (case.expected, "output", "changed"),
                                      (report, "cases", ()), (report.cases[0], "status", None)):
            with self.assertRaises(FrozenInstanceError):
                setattr(instance, attr, value)


class ReferenceSuiteTests(unittest.TestCase):
    def test_reference_suite_is_repeatable_and_socket_free(self):
        with patch("socket.socket", side_effect=AssertionError("Unexpected socket")), \
                patch("socket.create_connection", side_effect=AssertionError("Unexpected socket")):
            first = evaluate(reference_cases())
            second = evaluate(reference_cases())
        self.assertTrue(first.passed)
        self.assertEqual(first.passed_count, 10)
        self.assertEqual(first.summary(), second.summary())
        self.assertEqual({r.status for r in first.cases}, set(Status))

    def test_cli_returns_nonzero_for_regressions(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(), 0)
        self.assertEqual(json.loads(output.getvalue())["passed"], 10)
        with patch("agent.eval_suite.reference_cases", return_value=(simple(expected=Expected(Status.COMPLETED, "wrong")),)):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(), 1)
        self.assertEqual(json.loads(output.getvalue())["failed"], 1)


if __name__ == "__main__":
    unittest.main()
