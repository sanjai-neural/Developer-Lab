import contextlib
import io
import json
import unittest

from agent.__main__ import main
from agent.core import Action, Finish, Status, Tool, ToolRegistry, run_agent
from agent.planner import local_registry, offline_planner
from agent.permissions import ToolPermission


class AgentTests(unittest.TestCase):
    def test_two_step_workflow(self):
        result = run_agent("normalize and count", "  hello   world ", offline_planner, local_registry())
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(result.output, "2")
        self.assertEqual([o.tool for o in result.state.observations], ["normalize_text", "word_count"])

    def test_normalize_empty_text(self):
        result = run_agent("normalize text", "  ", offline_planner, local_registry())
        self.assertEqual(result.output, "")

    def test_exact_budget(self):
        result = run_agent("count words", "", offline_planner, local_registry(), max_steps=2)
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(result.output, "0")

    def test_budget_exhaustion_bounds_calls(self):
        calls = []
        def planner(state):
            calls.append(state)
            return Action("word_count", "hello")
        result = run_agent("loop", "", planner, local_registry(), max_steps=3)
        self.assertEqual(result.status, Status.BUDGET_EXHAUSTED)
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(result.state.observations), 3)

    def test_unknown_tool_fails_closed(self):
        result = run_agent("test", "", lambda state: Action("shell", "pwd"), local_registry())
        self.assertEqual(result.status, Status.FAILED)
        self.assertEqual(result.state.observations, ())

    def test_unknown_goal(self):
        result = run_agent("send email", "", offline_planner, local_registry())
        self.assertEqual(result.status, Status.FAILED)

    def test_tool_error_does_not_expose_details(self):
        def fail(text):
            raise RuntimeError("private detail")
        registry = ToolRegistry((Tool("fail", fail, ToolPermission.READ_ONLY),))
        result = run_agent("test", "", lambda state: Action("fail", ""), registry)
        self.assertEqual(result.status, Status.FAILED)
        self.assertNotIn("private detail", result.error)

    def test_duplicate_tools(self):
        with self.assertRaises(ValueError):
            ToolRegistry((Tool("same", str), Tool("same", str)))

    def test_bad_planner_output(self):
        result = run_agent("test", "", lambda state: None, local_registry())
        self.assertEqual(result.status, Status.FAILED)

    def test_bad_tool_result(self):
        result = run_agent("test", "", lambda state: Action("bad", ""), ToolRegistry((Tool("bad", len, ToolPermission.READ_ONLY),)))
        self.assertEqual(result.status, Status.FAILED)

    def test_invalid_budget(self):
        for budget in (0, -1, 101, True, 1.5):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                run_agent("test", "", offline_planner, local_registry(), max_steps=budget)

    def test_finish_without_tools(self):
        result = run_agent("test", "", lambda state: Finish("done"), ToolRegistry(()), max_steps=1)
        self.assertEqual(result.output, "done")
        self.assertEqual(result.state.observations, ())

    def test_cli_success(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["normalize and count", "a  b"]), 0)
        self.assertEqual(json.loads(output.getvalue()), {
            "status": "completed", "tools": ["normalize_text", "word_count"],
            "output": "2", "error": None,
        })

    def test_cli_budget_failure(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["count words", "a", "--max-steps", "1"]), 1)
        self.assertEqual(json.loads(output.getvalue())["status"], "budget_exhausted")
