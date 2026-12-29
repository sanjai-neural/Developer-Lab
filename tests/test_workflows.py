import json
import unittest
from dataclasses import FrozenInstanceError

from agent.core import Action, Finish, Observation, State, Status, Tool, ToolRegistry, run_agent
from agent.execution import ExecutionPolicy, TransientToolError
from agent.permissions import ApprovalRequest, ToolPermission
from agent.planning import PlanError
from agent.workflows import INPUT_SOURCE, WorkflowPlanner, WorkflowStep


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def record(name, transform):
            def execute(text):
                self.calls.append((name, text))
                return transform(text)
            return Tool(name, execute, ToolPermission.READ_ONLY)

        self.registry = ToolRegistry((
            record("normalize", lambda text: " ".join(text.split())),
            record("count", lambda text: str(len(text.split()))),
            record("upper", str.upper),
            record("report", lambda text: text),
        ))

    def test_branches_join_named_outputs_and_original_input(self):
        steps = (
            WorkflowStep("clean", "normalize"),
            WorkflowStep("count", "count", ("clean",)),
            WorkflowStep("uppercase", "upper", ("clean",)),
            WorkflowStep("report", "report", ("uppercase", "count", INPUT_SOURCE)),
        )
        planner = WorkflowPlanner("text report", steps, self.registry)
        result = run_agent("  TEXT REPORT ", '  café   "world"  ', planner, self.registry,
                           max_steps=planner.required_decisions)
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(planner.required_decisions, 5)
        self.assertEqual([name for name, _ in self.calls], ["normalize", "count", "upper", "report"])
        self.assertEqual(self.calls[1], ("count", 'café "world"'))
        self.assertEqual(self.calls[2], ("upper", 'café "world"'))
        self.assertEqual(json.loads(result.output), {
            "uppercase": 'CAFÉ "WORLD"', "count": "2", INPUT_SOURCE: '  café   "world"  ',
        })
        self.assertEqual(list(json.loads(result.output)), ["uppercase", "count", INPUT_SOURCE])
        # Result is from the declared final step, not a separate model interpretation.
        self.assertEqual(result.output, self.calls[-1][1])

    def test_repeated_tool_names_do_not_overwrite_step_outputs(self):
        planner = WorkflowPlanner("compare", (
            WorkflowStep("normalized", "normalize"),
            WorkflowStep("original_copy", "report"),
            WorkflowStep("normalized_copy", "report", ("normalized",)),
            WorkflowStep("comparison", "report", ("original_copy", "normalized_copy")),
        ), self.registry)
        result = run_agent("compare", "one   two", planner, self.registry)
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(json.loads(result.output), {
            "original_copy": "one   two", "normalized_copy": "one two",
        })
        self.assertEqual(self.calls[1], ("report", "one   two"))
        self.assertEqual(self.calls[2], ("report", "one two"))

    def test_one_source_is_raw_text_without_template_expansion(self):
        planner = WorkflowPlanner("test", (WorkflowStep("echo", "report"),), self.registry)
        raw = '$input { "step": "hello" }'
        result = run_agent("test", raw, planner, self.registry)
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(result.output, raw)
        self.assertEqual(self.calls, [("report", raw)])

    def test_empty_output_is_not_treated_as_missing(self):
        planner = WorkflowPlanner("test", (
            WorkflowStep("clean", "normalize"),
            WorkflowStep("report", "report", ("clean",)),
        ), self.registry)
        result = run_agent("test", "   ", planner, self.registry)
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(result.output, "")
        self.assertEqual(self.calls[-1], ("report", ""))

    def test_reusable_plan_uses_only_current_run_observations(self):
        planner = WorkflowPlanner("test", (
            WorkflowStep("clean", "normalize"),
            WorkflowStep("report", "report", ("clean", INPUT_SOURCE)),
        ), self.registry)
        for raw in (" a  b ", " x "):
            result = run_agent("test", raw, planner, self.registry)
            self.assertEqual(result.status, Status.COMPLETED)
            self.assertEqual(json.loads(result.output), {"clean": " ".join(raw.split()), INPUT_SOURCE: raw})

    def test_goal_and_history_checked_at_each_decision(self):
        planner = WorkflowPlanner("test", (
            WorkflowStep("clean", "normalize"),
            WorkflowStep("report", "report", ("clean",)),
        ), self.registry)
        self.assertEqual(planner(State("test", "raw")), Action("normalize", "raw"))
        first = Observation("normalize", "clean")
        self.assertEqual(planner(State("test", "raw", (first,))), Action("report", "clean"))
        self.assertEqual(planner(State("test", "raw", (first, Observation("report", "result")))),
                         Finish("result"))
        for state in (
            State("other", "raw"),
            State("test", "raw", (Observation("report", "wrong"),)),
            State("test", "raw", (Observation("normalize", 123),)),
            State("test", "raw", (first, Observation("report", "ok"), first)),
        ):
            with self.subTest(state=state), self.assertRaises(PlanError):
                planner(state)

    def test_invalid_workflows_rejected_before_any_tool_executes(self):
        first = WorkflowStep("a", "normalize")
        cases = (
            ("", (first,)),
            ("test", ()),
            ("test", [first]),
            ("test", (first,) * 100),
            ("test", ("normalize",)),
            ("test", (WorkflowStep("", "normalize"),)),
            ("test", (WorkflowStep(INPUT_SOURCE, "normalize"),)),
            ("test", (WorkflowStep("a" * 65, "normalize"),)),
            ("test", (WorkflowStep("bad ID", "normalize"),)),
            ("test", (WorkflowStep(1, "normalize"),)),
            ("test", (first, WorkflowStep("a", "report", ("a",)))),
            ("test", (first, WorkflowStep("b", "missing", ("a",)))),
            ("test", (first, WorkflowStep("b", [], ("a",)))),
            ("test", (first, WorkflowStep("b", "report", ()))),
            ("test", (first, WorkflowStep("b", "report", ["a"]))),
            ("test", (first, WorkflowStep("b", "report", ("a", "a")))),
            ("test", (first, WorkflowStep("b", "report", ("missing",)))),
            ("test", (first, WorkflowStep("b", "report", ("b",)))),
            ("test", (WorkflowStep("a", "normalize", ("b",)), WorkflowStep("b", "report", ("a",)))),
            ("test", (first, WorkflowStep("b", "report", ([],)))),
            ("test", (first, WorkflowStep("b", "report"))),  # unused first step
        )
        for goal, steps in cases:
            with self.subTest(goal=goal, steps=steps), self.assertRaises(PlanError):
                WorkflowPlanner(goal, steps, self.registry)
        self.assertEqual(self.calls, [])

    def test_plan_and_step_immutable(self):
        step = WorkflowStep("a", "normalize")
        planner = WorkflowPlanner("test", (step,), self.registry)
        with self.assertRaises(FrozenInstanceError):
            step.sources = ("elsewhere",)
        with self.assertRaises(FrozenInstanceError):
            planner.steps = ()

    def test_maximum_workflow_budget(self):
        steps = tuple(WorkflowStep(f"s{i}", "report", (f"s{i-1}",) if i else (INPUT_SOURCE,))
                      for i in range(99))
        planner = WorkflowPlanner("test", steps, self.registry)
        result = run_agent("test", "x", planner, self.registry, max_steps=100)
        self.assertEqual(planner.required_decisions, 100)
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(result.output, "x")
        self.assertEqual(len(self.calls), 99)

    def test_runtime_budget_remains_authoritative(self):
        planner = WorkflowPlanner("test", (
            WorkflowStep("a", "normalize"),
            WorkflowStep("b", "count", ("a",)),
        ), self.registry)
        result = run_agent("test", "one   two", planner, self.registry, max_steps=1)
        self.assertEqual(result.status, Status.BUDGET_EXHAUSTED)
        self.assertEqual(self.calls, [("normalize", "one   two")])
        self.assertIsNone(result.output)

    def test_approval_gate_blocks_entire_remaining_workflow(self):
        calls = []
        registry = ToolRegistry((
            Tool("local", lambda text: calls.append("local") or text, ToolPermission.READ_ONLY),
            Tool("approval", lambda text: calls.append("approval") or text, ToolPermission.APPROVAL_REQUIRED),
            Tool("final", lambda text: calls.append("final") or text, ToolPermission.READ_ONLY),
        ))
        planner = WorkflowPlanner("test", (
            WorkflowStep("a", "local"),
            WorkflowStep("b", "approval", ("a",)),
            WorkflowStep("c", "final", ("b",)),
        ), registry)
        result = run_agent("test", "x", planner, registry)
        self.assertEqual(result.status, Status.APPROVAL_REQUIRED)
        self.assertEqual(calls, ["local"])
        self.assertEqual(result.state.observations, (Observation("local", "x"),))

    def test_join_approval_receives_exact_joined_input(self):
        approvals = []
        calls = []
        registry = ToolRegistry((
            Tool("local", str.upper, ToolPermission.READ_ONLY),
            Tool("approved", lambda text: calls.append(text) or text, ToolPermission.APPROVAL_REQUIRED),
        ), approval=lambda request: approvals.append(request) or False)
        planner = WorkflowPlanner("test", (
            WorkflowStep("a", "local"),
            WorkflowStep("b", "approved", ("a", INPUT_SOURCE)),
        ), registry)
        result = run_agent("test", "x", planner, registry)
        self.assertEqual(result.status, Status.PERMISSION_DENIED)
        self.assertEqual(approvals, [ApprovalRequest("approved", '{"a":"X","$input":"x"}')])
        self.assertEqual(calls, [])

    def test_failure_stops_dependents(self):
        def fail(text):
            raise RuntimeError("private detail")

        registry = ToolRegistry((
            Tool("fail", fail, ToolPermission.READ_ONLY),
            Tool("later", lambda text: self.calls.append(text) or text, ToolPermission.READ_ONLY),
        ))
        planner = WorkflowPlanner("test", (
            WorkflowStep("a", "fail"),
            WorkflowStep("b", "later", ("a",)),
        ), registry)
        result = run_agent("test", "x", planner, registry)
        self.assertEqual(result.status, Status.FAILED)
        self.assertEqual(result.error, "Execution failed: RuntimeError")
        self.assertEqual(self.calls, [])
        self.assertEqual(result.state.observations, ())

    def test_safe_retry_produces_only_one_named_result(self):
        attempts = []

        def flaky(text):
            attempts.append(text)
            if len(attempts) == 1:
                raise TransientToolError()
            return text.upper()

        registry = ToolRegistry((
            Tool("flaky", flaky, ToolPermission.READ_ONLY, retry_safe=True),
            Tool("report", lambda text: text, ToolPermission.READ_ONLY),
        ))
        planner = WorkflowPlanner("test", (
            WorkflowStep("upper", "flaky"),
            WorkflowStep("report", "report", ("upper", INPUT_SOURCE)),
        ), registry)
        result = run_agent("test", "x", planner, registry, policy=ExecutionPolicy(max_attempts=2))
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(attempts, ["x", "x"])
        self.assertEqual(json.loads(result.output), {"upper": "X", INPUT_SOURCE: "x"})
        self.assertEqual(len(result.state.observations), 2)

    def test_timeout_stops_dependents_and_discards_late_value(self):
        time = [0.0]

        def slow(text):
            time[0] += 2
            return text

        registry = ToolRegistry((
            Tool("slow", slow, ToolPermission.READ_ONLY),
            Tool("later", lambda text: self.calls.append(text) or text, ToolPermission.READ_ONLY),
        ))
        planner = WorkflowPlanner("test", (
            WorkflowStep("a", "slow"),
            WorkflowStep("b", "later", ("a",)),
        ), registry)
        result = run_agent("test", "x", planner, registry,
                           policy=ExecutionPolicy(tool_timeout_seconds=1), clock=lambda: time[0])
        self.assertEqual(result.status, Status.TIMED_OUT)
        self.assertEqual(result.state.observations, ())
        self.assertEqual(self.calls, [])
