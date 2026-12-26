import unittest

from agent.core import Action, Finish, Observation, State, Status, Tool, ToolRegistry, run_agent
from agent.permissions import ToolPermission
from agent.planning import PlanError, SequentialPlanner
from agent.planner import OFFLINE_GOALS, local_registry, offline_planner


class PlanningTests(unittest.TestCase):
    def test_plan_runs_through_same_runtime(self):
        registry = local_registry()
        planner = SequentialPlanner("normalize and count", ("normalize_text", "word_count"), registry)
        result = run_agent("  NORMALIZE AND COUNT  ", "  one   two ", planner, registry,
                           max_steps=planner.required_decisions)
        self.assertEqual(planner.required_decisions, 3)
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(result.output, "2")
        self.assertEqual(result.state.observations, (
            Observation("normalize_text", "one two"), Observation("word_count", "2"),
        ))

    def test_history_drives_next_step_and_finish(self):
        planner = SequentialPlanner("test", ("normalize_text", "word_count"), local_registry())
        self.assertEqual(planner(State("test", "raw")), Action("normalize_text", "raw"))
        first = Observation("normalize_text", "clean")
        self.assertEqual(planner(State("test", "raw", (first,))), Action("word_count", "clean"))
        self.assertEqual(planner(State("test", "raw", (first, Observation("word_count", "1")))), Finish("1"))

    def test_wrong_goal_or_observation_sequence_rejected(self):
        planner = SequentialPlanner("test", ("normalize_text", "word_count"), local_registry())
        states = (
            State("other", ""),
            State("test", "", (Observation("word_count", "0"),)),
            State("test", "", (Observation("normalize_text", "x"), Observation("normalize_text", "x"))),
            State("test", "", (Observation("normalize_text", "x"), Observation("word_count", "1"),
                               Observation("word_count", "1"))),
        )
        for state in states:
            with self.subTest(state=state), self.assertRaises(PlanError):
                planner(state)

    def test_entire_plan_validated_before_any_execution(self):
        calls = []
        registry = ToolRegistry((Tool("first", lambda text: calls.append(text) or text, ToolPermission.READ_ONLY),))
        with self.assertRaises(PlanError):
            SequentialPlanner("test", ("first", "missing"), registry)
        self.assertEqual(calls, [])

    def test_invalid_plans_are_rejected(self):
        registry = local_registry()
        cases = (
            ("", ("word_count",)),
            ("  ", ("word_count",)),
            ("test", ()),
            ("test", ["word_count"]),
            ("test", ("word_count",) * 100),
            ("test", ("",)),
            ("test", (None,)),
        )
        for goal, steps in cases:
            with self.subTest(goal=goal, steps=steps), self.assertRaises(PlanError):
                SequentialPlanner(goal, steps, registry)

    def test_exact_upper_bound_and_repeated_tool_names(self):
        registry = local_registry()
        planner = SequentialPlanner("test", ("normalize_text",) * 99, registry)
        self.assertEqual(planner.required_decisions, 100)
        result = run_agent("test", "x", planner, registry, max_steps=100)
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(len(result.state.observations), 99)

    def test_plan_does_not_override_runtime_budget(self):
        registry = local_registry()
        planner = SequentialPlanner("test", ("normalize_text", "word_count"), registry)
        result = run_agent("test", "a b", planner, registry, max_steps=1)
        self.assertEqual(result.status, Status.BUDGET_EXHAUSTED)
        self.assertEqual(len(result.state.observations), 1)

    def test_plan_validation_does_not_grant_permission(self):
        calls = []
        registry = ToolRegistry((Tool("demo", lambda text: calls.append(text) or text,
                                      ToolPermission.APPROVAL_REQUIRED),))
        planner = SequentialPlanner("test", ("demo",), registry)
        result = run_agent("test", "x", planner, registry)
        self.assertEqual(result.status, Status.APPROVAL_REQUIRED)
        self.assertEqual(calls, [])

    def test_execution_registry_remains_authoritative(self):
        planner = SequentialPlanner("test", ("word_count",), local_registry())
        result = run_agent("test", "x", planner, ToolRegistry(()))
        self.assertEqual(result.status, Status.FAILED)
        self.assertEqual(result.state.observations, ())

    def test_reference_policy_uses_validated_plans(self):
        self.assertEqual(OFFLINE_GOALS, ("count words", "normalize text", "normalize and count"))
        with self.assertRaises(PlanError):
            offline_planner(State("normalize and count", "", (Observation("word_count", "0"),)))

    def test_reference_goals_are_all_executable(self):
        for goal, expected in (("count words", "2"), ("normalize text", "one two"),
                               ("normalize and count", "2")):
            with self.subTest(goal=goal):
                result = run_agent(goal, "  one   two ", offline_planner, local_registry())
                self.assertEqual(result.status, Status.COMPLETED)
                self.assertEqual(result.output, expected)
