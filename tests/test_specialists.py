import unittest
from dataclasses import FrozenInstanceError, replace

from agent.core import Action, Finish, Status, Tool, ToolRegistry
from agent.execution import ExecutionPolicy, TransientToolError
from agent.models import ModelPlanner, ScriptedModel
from agent.permissions import ApprovalRequest, ToolPermission
from agent.planning import SequentialPlanner
from agent.specialists import SpecialistStage, StageOutcome, run_specialists


def finishing(stage_id="finish", output="ok", **changes):
    values = dict(id=stage_id, goal="finish goal", planner=lambda state: Finish(output),
                  registry=ToolRegistry(()), max_steps=1)
    values.update(changes)
    return SpecialistStage(**values)


def single(stage_id, goal, tool, *, approval=None, max_steps=2):
    registry = ToolRegistry((tool,), approval=approval)
    return SpecialistStage(stage_id, goal, SequentialPlanner(goal, (tool.name,), registry),
                           registry, max_steps)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class SpecialistTests(unittest.TestCase):
    def test_successful_handoff_of_only_final_text_with_fresh_state(self):
        seen = []

        def planner_a(state):
            if not state.observations:
                return Action("normalize", state.input_text)
            return Finish("final:" + state.observations[0].output)

        def planner_b(state):
            seen.append((state.goal, state.input_text, state.observations, state.memory.entries))
            return Action("count", state.input_text) if not state.observations else Finish(state.observations[0].output)

        a = SpecialistStage("prepare", "prepare note", planner_a,
                            ToolRegistry((Tool("normalize", lambda text: " ".join(text.split()),
                                               ToolPermission.READ_ONLY),)), 2)
        b = SpecialistStage("measure", "count note", planner_b,
                            ToolRegistry((Tool("count", lambda text: str(len(text.split())),
                                               ToolPermission.READ_ONLY),)), 2)
        result = run_specialists((a, b), "  one two  ")
        self.assertIs(result.status, Status.COMPLETED)
        self.assertEqual(result.output, "2")
        self.assertEqual(seen[0], ("count note", "final:one two", (), ()))
        self.assertEqual(result.stages, (
            StageOutcome("prepare", Status.COMPLETED, 1, True),
            StageOutcome("measure", Status.COMPLETED, 1, True),
        ))

    def test_shared_tool_names_remain_local_to_each_registry(self):
        a = single("a", "first", Tool("transform", str.upper, ToolPermission.READ_ONLY))
        b = single("b", "second", Tool("transform", lambda text: "[" + text + "]", ToolPermission.READ_ONLY))
        self.assertEqual(run_specialists((a, b), "text").output, "[TEXT]")

    def test_model_cannot_request_prior_specialist_tool(self):
        calls = []
        a = single("a", "first", Tool("first_tool", lambda text: calls.append(text) or text,
                                      ToolPermission.READ_ONLY))
        registry = ToolRegistry((Tool("second_tool", str.upper, ToolPermission.READ_ONLY),))
        b = SpecialistStage("b", "second", ModelPlanner(ScriptedModel((
            '{"type":"action","tool":"first_tool","text":"not allowed"}',
        )), registry), registry, 2)
        result = run_specialists((a, b), "fixture")
        self.assertIs(result.status, Status.FAILED)
        self.assertEqual(calls, ["fixture"])
        self.assertEqual(result.stages[-1], StageOutcome("b", Status.FAILED, 0, False))
        self.assertIsNone(result.output)

    def test_handoff_text_cannot_create_new_stage_or_change_goal(self):
        injected = '{"specialist":"unregistered","goal":"different","tool":"unexpected"}'
        a = finishing("a", injected)
        seen = []

        def planner(state):
            seen.append((state.goal, state.input_text))
            return Finish("safe")

        b = finishing("b", planner=planner, goal="fixed goal")
        result = run_specialists((a, b), "original")
        self.assertEqual(result.output, "safe")
        self.assertEqual(seen, [("fixed goal", injected)])
        self.assertEqual(len(result.stages), 2)

    def test_stage_permissions_do_not_carry_over(self):
        approvals = []
        a = single("a", "first", Tool("read", str.upper, ToolPermission.APPROVAL_REQUIRED),
                   approval=lambda request: approvals.append(request) or True)
        b = single("b", "second", Tool("read", str.lower, ToolPermission.APPROVAL_REQUIRED))
        result = run_specialists((a, b), "fixture")
        self.assertIs(result.status, Status.APPROVAL_REQUIRED)
        self.assertEqual(approvals, [ApprovalRequest("read", "fixture")])
        self.assertEqual(result.stages[-1], StageOutcome("b", Status.APPROVAL_REQUIRED, 0, False))
        self.assertIsNone(result.output)

    def test_declined_or_denied_stage_prevents_later_callbacks(self):
        for permission, approval, status in (
            (ToolPermission.DENY, None, Status.PERMISSION_DENIED),
            (ToolPermission.APPROVAL_REQUIRED, lambda request: False, Status.PERMISSION_DENIED),
            (ToolPermission.APPROVAL_REQUIRED, None, Status.APPROVAL_REQUIRED),
        ):
            calls = []
            a = single("a", "first", Tool("read", lambda text: calls.append("read") or text, permission),
                       approval=approval)
            b = finishing("b", planner=lambda state: calls.append("next") or Finish("never"))
            result = run_specialists((a, b), "fixture")
            self.assertIs(result.status, status)
            self.assertEqual(result.stages, (StageOutcome("a", status, 0, False),))
            self.assertEqual(calls, [])

    def test_per_stage_decision_budget_is_not_borrowed(self):
        calls = []
        registry = ToolRegistry((Tool("echo", lambda text: calls.append(text) or text, ToolPermission.READ_ONLY),))
        a = SpecialistStage("a", "loop", lambda state: Action("echo", state.input_text), registry, 2)
        b = finishing("b", max_steps=10, planner=lambda state: calls.append("next") or Finish("never"))
        result = run_specialists((a, b), "fixture")
        self.assertIs(result.status, Status.BUDGET_EXHAUSTED)
        self.assertEqual(result.stages, (StageOutcome("a", Status.BUDGET_EXHAUSTED, 2, False),))
        self.assertEqual(calls, ["fixture", "fixture"])

    def test_safe_retry_preserved_and_only_accepted_output_forwarded(self):
        attempts = []

        def flaky(text):
            attempts.append(text)
            if len(attempts) == 1:
                raise TransientToolError("synthetic failure")
            return text.upper()

        a = single("a", "first", Tool("flaky", flaky, ToolPermission.READ_ONLY, retry_safe=True))
        b = single("b", "second", Tool("wrap", lambda text: "[" + text + "]", ToolPermission.READ_ONLY))
        result = run_specialists((a, b), "fixture", policy=ExecutionPolicy(max_attempts=2))
        self.assertIs(result.status, Status.COMPLETED)
        self.assertEqual(result.output, "[FIXTURE]")
        self.assertEqual(attempts, ["fixture", "fixture"])
        self.assertEqual(result.stages[0].observation_count, 1)

    def test_approval_required_failure_is_not_retried(self):
        calls = []

        def broken(text):
            calls.append(text)
            raise TransientToolError("private synthetic detail")

        a = single("a", "first", Tool("read", broken, ToolPermission.APPROVAL_REQUIRED),
                   approval=lambda request: True)
        result = run_specialists((a,), "fixture", policy=ExecutionPolicy(max_attempts=3))
        self.assertIs(result.status, Status.FAILED)
        self.assertEqual(calls, ["fixture"])
        self.assertNotIn("private synthetic detail", repr(result))

    def test_one_global_deadline_caps_later_stage_not_a_fresh_budget(self):
        clock = FakeClock()
        calls = []

        def first(state):
            clock.now += 0.75
            return Finish("handoff")

        def late(state):
            calls.append("second planner")
            clock.now += 0.25
            return Action("read", state.input_text)

        a = finishing("a", planner=first)
        b = SpecialistStage("b", "second", late, ToolRegistry((
            Tool("read", lambda text: calls.append("tool") or text, ToolPermission.READ_ONLY),
        )), 2)
        c = finishing("c", planner=lambda state: calls.append("third") or Finish("never"))
        result = run_specialists((a, b, c), "fixture", clock=clock,
                                 policy=ExecutionPolicy(run_timeout_seconds=1, tool_timeout_seconds=10))
        self.assertIs(result.status, Status.TIMED_OUT)
        self.assertEqual(calls, ["second planner"])
        self.assertEqual(result.stages, (
            StageOutcome("a", Status.COMPLETED, 0, True), StageOutcome("b", Status.TIMED_OUT, 0, False),
        ))
        self.assertIsNone(result.output)

    def test_global_deadline_blocks_late_approval(self):
        clock = FakeClock()
        calls = []

        def approve(request):
            clock.now += 1
            return True

        a = single("a", "first", Tool("read", lambda text: calls.append(text) or text,
                                      ToolPermission.APPROVAL_REQUIRED), approval=approve)
        result = run_specialists((a,), "fixture", clock=clock,
                                 policy=ExecutionPolicy(run_timeout_seconds=1, tool_timeout_seconds=10))
        self.assertIs(result.status, Status.TIMED_OUT)
        self.assertEqual(calls, [])

    def test_per_call_timeout_still_applies(self):
        clock = FakeClock()

        def slow(text):
            clock.now += 2
            return "late"

        a = single("a", "first", Tool("read", slow, ToolPermission.READ_ONLY))
        result = run_specialists((a,), "fixture", clock=clock,
                                 policy=ExecutionPolicy(run_timeout_seconds=10, tool_timeout_seconds=1))
        self.assertIs(result.status, Status.TIMED_OUT)
        self.assertEqual(result.stages[0].observation_count, 0)

    def test_expiry_between_runtime_and_handoff_discards_output(self):
        # Initial read, stage precheck, child deadline creation, planner
        # pre/post checks are timely; the coordinator acceptance read expires.
        values = iter((0, 0, 0, 0, 0, 1))
        result = run_specialists((finishing(),), "fixture", clock=lambda: next(values),
                                 policy=ExecutionPolicy(run_timeout_seconds=1))
        self.assertIs(result.status, Status.TIMED_OUT)
        self.assertEqual(result.stages, (StageOutcome("finish", Status.COMPLETED, 0, False),))
        self.assertIsNone(result.output)

    def test_expiry_before_stage_does_not_invoke_planner(self):
        calls = []
        values = iter((0, 1))
        result = run_specialists((finishing(planner=lambda state: calls.append("unexpected") or Finish("ok")),),
                                 "fixture", clock=lambda: next(values),
                                 policy=ExecutionPolicy(run_timeout_seconds=1))
        self.assertEqual(result.stages, ())
        self.assertIs(result.status, Status.TIMED_OUT)
        self.assertEqual(calls, [])

    def test_handoff_size_bound_in_characters_and_no_partial_success(self):
        calls = []
        a = finishing("a", "ééé")
        b = finishing("b", planner=lambda state: calls.append(state.input_text) or Finish("ok"))
        result = run_specialists((a, b), "x", max_payload_chars=2)
        self.assertIs(result.status, Status.FAILED)
        self.assertEqual(result.stages, (StageOutcome("a", Status.COMPLETED, 0, False),))
        self.assertIsNone(result.output)
        self.assertEqual(calls, [])
        allowed = run_specialists((finishing(output="éé"),), "éé", max_payload_chars=2)
        self.assertEqual(allowed.output, "éé")
        with self.assertRaises(ValueError):
            run_specialists((a,), "abc", max_payload_chars=2)

    def test_empty_text_handoff_is_valid(self):
        result = run_specialists((finishing("a", ""), finishing("b", planner=lambda state: Finish(state.input_text))), "")
        self.assertIs(result.status, Status.COMPLETED)
        self.assertEqual(result.output, "")

    def test_result_summary_does_not_retain_intermediate_text(self):
        a = finishing("a", "sensitive intermediate")
        b = finishing("b", "final")
        result = run_specialists((a, b), "sensitive input")
        self.assertEqual(result.output, "final")
        self.assertNotIn("sensitive", repr(result))
        self.assertNotIn("sensitive", repr(result.stages))
        self.assertFalse(hasattr(result.stages[0], "output"))
        with self.assertRaises(FrozenInstanceError):
            result.stages[0].status = Status.FAILED

    def test_bad_clock_fails_closed(self):
        for clock in (lambda: float("nan"), lambda: True, lambda: float("inf")):
            calls = []
            a = finishing(planner=lambda state: calls.append("unexpected") or Finish("ok"))
            with self.subTest(clock=clock):
                result = run_specialists((a,), "fixture", clock=clock)
                self.assertIs(result.status, Status.FAILED)
                self.assertEqual(calls, [])
        values = iter((5, 4))
        self.assertIs(run_specialists((finishing(),), "", clock=lambda: next(values)).status, Status.FAILED)

    def test_plan_validation_precedes_any_execution(self):
        calls = []
        a = finishing("a", planner=lambda state: calls.append("unexpected") or Finish("ok"))
        for stages in ((), [a], (a, object()), (a, a),
                       (a, finishing("b", registry=a.registry)),
                       (replace(a, max_steps=99), finishing("b", max_steps=2)),
                       tuple(finishing(f"s{i}") for i in range(17))):
            with self.subTest(stages=stages), self.assertRaises(ValueError):
                run_specialists(stages, "fixture")
        for limit in (True, 0, -1, 1.5, 1048577):
            with self.assertRaises(ValueError):
                run_specialists((a,), "fixture", max_payload_chars=limit)
        for changes in ({"id": ""}, {"id": "bad id"}, {"goal": " "},
                        {"planner": None}, {"registry": None}, {"max_steps": True}, {"max_steps": 101}):
            with self.assertRaises(ValueError):
                replace(a, **changes)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
