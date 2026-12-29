import contextlib
import io
import json
import unittest
from dataclasses import FrozenInstanceError, asdict

from agent.__main__ import main
from agent.audit import AuditKind
from agent.core import Action, Finish, Status, Tool, ToolRegistry, run_agent
from agent.execution import ExecutionPolicy, TransientToolError
from agent.memory import InMemoryStore
from agent.permissions import ToolPermission
from agent.planner import local_registry, offline_planner


def kinds(result):
    return [event.kind for event in result.audit_events]


def encoded(result):
    return json.dumps([asdict(event) for event in result.audit_events])


class AuditTests(unittest.TestCase):
    def test_default_disabled_and_explicit_false(self):
        for options in ({}, {"audit": False}):
            with self.subTest(options=options):
                result = run_agent("count words", "one two", offline_planner, local_registry(), **options)
                self.assertEqual(result.status, Status.COMPLETED)
                self.assertEqual(result.output, "2")
                self.assertEqual(result.audit_events, ())

    def test_successful_trace_is_ordered_and_has_registered_slots(self):
        result = run_agent("normalize and count", " one  two ", offline_planner, local_registry(), audit=True)
        self.assertEqual(result.status, Status.COMPLETED)
        step = [
            AuditKind.PLANNER_REQUESTED, AuditKind.ACTION_SELECTED, AuditKind.TOOL_SELECTED,
            AuditKind.PERMISSION_REQUESTED, AuditKind.PERMISSION_GRANTED,
            AuditKind.ATTEMPT_REQUESTED, AuditKind.ATTEMPT_ACCEPTED,
        ]
        self.assertEqual(kinds(result), [AuditKind.RUN_STARTED, *step, *step,
                                        AuditKind.PLANNER_REQUESTED, AuditKind.FINISH_SELECTED,
                                        AuditKind.RUN_FINISHED])
        self.assertEqual([e.sequence for e in result.audit_events], list(range(1, 19)))
        self.assertEqual([e.decision for e in result.audit_events], [0] + [1]*7 + [2]*7 + [3]*3)
        self.assertEqual([e.tool_slot for e in result.audit_events if e.kind is AuditKind.TOOL_SELECTED], [0, 1])
        self.assertEqual(result.audit_events[-1].status, "completed")
        self.assertEqual(result.output, "2")

    def test_events_are_immutable_and_runs_do_not_share_history(self):
        registry = local_registry()
        first = run_agent("count words", "one", offline_planner, registry, audit=True)
        second = run_agent("count words", "one two", offline_planner, registry, audit=True)
        self.assertIsInstance(first.audit_events, tuple)
        self.assertEqual(first.audit_events, second.audit_events)
        self.assertIsNot(first.audit_events, second.audit_events)
        with self.assertRaises(FrozenInstanceError):
            first.audit_events[0].sequence = 999
        self.assertEqual(first.output, "1")
        self.assertEqual(second.output, "2")

    def test_sensitive_values_never_enter_events_even_on_failure(self):
        secrets = ("secret-goal", "secret-input", "secret-tool-name", "secret-argument",
                   "secret-output", "secret-finish", "secret-memory", "secret-error", "secret-unknown")
        goal, original, name, arg, output, final, mem, error, unknown = secrets
        store = InMemoryStore()
        store.put("context", mem)

        def fail(text):
            raise RuntimeError(error)

        registry = ToolRegistry((
            Tool(name, lambda text: output, ToolPermission.READ_ONLY),
            Tool("fail", fail, ToolPermission.READ_ONLY),
        ))
        for decision in (Finish(final), Action("fail", arg), Action(unknown, arg)):
            result = run_agent(goal, original, lambda state: decision if state.observations else Action(name, arg),
                               registry, memory=store.snapshot(), audit=True)
            trace = encoded(result)
            for value in secrets:
                self.assertNotIn(value, trace)
            self.assertEqual(result.state.observations[0].output, output)

    def test_unknown_or_malformed_tool_has_no_slot_or_attempt(self):
        for action in (Action("secret-unknown", "secret-argument"), Action(None, "x"), Action("word_count", 9)):
            result = run_agent("test", "", lambda state: action, local_registry(), audit=True)
            self.assertEqual(result.status, Status.FAILED)
            self.assertEqual(kinds(result), [AuditKind.RUN_STARTED, AuditKind.PLANNER_REQUESTED,
                                            AuditKind.ACTION_SELECTED, AuditKind.TOOL_REJECTED,
                                            AuditKind.RUN_FINISHED])
            self.assertTrue(all(e.tool_slot is None for e in result.audit_events))
            self.assertNotIn("secret-unknown", encoded(result))

    def test_denied_and_missing_approval_stop_before_attempt(self):
        for permission, expected in ((ToolPermission.DENY, Status.PERMISSION_DENIED),
                                     (ToolPermission.APPROVAL_REQUIRED, Status.APPROVAL_REQUIRED)):
            calls = []
            registry = ToolRegistry((Tool("demo", lambda text: calls.append(text) or text, permission),))
            result = run_agent("test", "private", lambda state: Action("demo", state.input_text),
                               registry, audit=True)
            self.assertEqual(result.status, expected)
            self.assertEqual(kinds(result)[-3:], [AuditKind.PERMISSION_REQUESTED,
                                                 AuditKind.PERMISSION_BLOCKED, AuditKind.RUN_FINISHED])
            self.assertEqual(result.audit_events[-1].status, expected.value)
            self.assertNotIn(AuditKind.ATTEMPT_REQUESTED, kinds(result))
            self.assertEqual(calls, [])

    def test_declined_or_malformed_approval_is_blocked(self):
        for answer in (False, None, "yes"):
            calls = []
            registry = ToolRegistry((
                Tool("demo", lambda text: calls.append(text) or text, ToolPermission.APPROVAL_REQUIRED),
            ), approval=lambda request: answer)
            result = run_agent("test", "", lambda state: Action("demo", "private"), registry, audit=True)
            self.assertEqual(result.status, Status.PERMISSION_DENIED)
            self.assertIn(AuditKind.PERMISSION_BLOCKED, kinds(result))
            self.assertEqual(calls, [])

    def test_grant_is_checked_each_time_and_remains_metadata_only(self):
        approved = []
        calls = []
        registry = ToolRegistry((
            Tool("demo", lambda text: calls.append(text) or text, ToolPermission.APPROVAL_REQUIRED),
        ), approval=lambda request: approved.append(request.text) or True)
        result = run_agent("test", "", lambda state: Action("demo", "secret-input"),
                           registry, audit=True, max_steps=2)
        self.assertEqual(result.status, Status.BUDGET_EXHAUSTED)
        self.assertEqual(kinds(result).count(AuditKind.PERMISSION_GRANTED), 2)
        self.assertEqual(approved, ["secret-input", "secret-input"])
        self.assertEqual(calls, approved)
        self.assertNotIn("secret-input", encoded(result))

    def test_retry_outcomes_and_attempt_numbers(self):
        attempts = []

        def flaky(text):
            attempts.append(text)
            if len(attempts) < 3:
                raise TransientToolError("private details")
            return "ok"

        registry = ToolRegistry((Tool("flaky", flaky, ToolPermission.READ_ONLY, retry_safe=True),))
        result = run_agent("test", "", lambda state: Finish("done") if state.observations else Action("flaky", "x"),
                           registry, policy=ExecutionPolicy(max_attempts=3), audit=True)
        self.assertEqual(result.status, Status.COMPLETED)
        attempt_events = [(e.kind, e.attempt) for e in result.audit_events if e.attempt is not None]
        self.assertEqual(attempt_events, [
            (AuditKind.ATTEMPT_REQUESTED, 1), (AuditKind.ATTEMPT_RETRY, 1),
            (AuditKind.ATTEMPT_REQUESTED, 2), (AuditKind.ATTEMPT_RETRY, 2),
            (AuditKind.ATTEMPT_REQUESTED, 3), (AuditKind.ATTEMPT_ACCEPTED, 3),
        ])
        self.assertEqual(len(result.state.observations), 1)
        self.assertNotIn("private details", encoded(result))

    def test_retry_exhaustion_records_terminal_failure_not_another_retry(self):
        def fail(text):
            raise TransientToolError("private details")

        registry = ToolRegistry((Tool("flaky", fail, ToolPermission.READ_ONLY, retry_safe=True),))
        result = run_agent("test", "", lambda state: Action("flaky", "x"), registry,
                           policy=ExecutionPolicy(max_attempts=2), audit=True)
        self.assertEqual(result.status, Status.FAILED)
        self.assertEqual(kinds(result).count(AuditKind.ATTEMPT_RETRY), 1)
        self.assertEqual(result.audit_events[-2].kind, AuditKind.ATTEMPT_FAILED)
        self.assertEqual(result.audit_events[-2].attempt, 2)
        self.assertEqual(result.audit_events[-1].status, "failed")

    def test_permanent_error_or_bad_output_is_not_accepted_or_retried(self):
        def fail(text):
            raise ValueError("secret details")

        for operation in (fail, lambda text: 12):
            registry = ToolRegistry((Tool("demo", operation, ToolPermission.READ_ONLY, retry_safe=True),))
            result = run_agent("test", "", lambda state: Action("demo", "x"), registry,
                               policy=ExecutionPolicy(max_attempts=3), audit=True)
            self.assertEqual(result.status, Status.FAILED)
            self.assertEqual(kinds(result).count(AuditKind.ATTEMPT_REQUESTED), 1)
            self.assertEqual(kinds(result)[-2:], [AuditKind.ATTEMPT_FAILED, AuditKind.RUN_FINISHED])
            self.assertEqual(result.state.observations, ())

    def test_late_approval_is_blocked_and_no_tool_attempt_is_requested(self):
        clock = [0.0]
        calls = []

        def approve(request):
            clock[0] += 2
            return True

        registry = ToolRegistry((
            Tool("demo", lambda text: calls.append(text) or text, ToolPermission.APPROVAL_REQUIRED),
        ), approval=approve)
        result = run_agent("test", "", lambda state: Action("demo", "x"), registry,
                           policy=ExecutionPolicy(tool_timeout_seconds=1), clock=lambda: clock[0], audit=True)
        self.assertEqual(result.status, Status.TIMED_OUT)
        self.assertIn(AuditKind.PERMISSION_BLOCKED, kinds(result))
        self.assertNotIn(AuditKind.PERMISSION_GRANTED, kinds(result))
        self.assertNotIn(AuditKind.ATTEMPT_REQUESTED, kinds(result))
        self.assertEqual(calls, [])

    def test_late_tool_result_never_records_acceptance(self):
        clock = [0.0]

        def late(text):
            clock[0] += 2
            return "private result"

        registry = ToolRegistry((Tool("late", late, ToolPermission.READ_ONLY),))
        result = run_agent("test", "", lambda state: Action("late", "x"), registry,
                           policy=ExecutionPolicy(tool_timeout_seconds=1), clock=lambda: clock[0], audit=True)
        self.assertEqual(result.status, Status.TIMED_OUT)
        self.assertEqual(kinds(result)[-3:], [AuditKind.ATTEMPT_REQUESTED, AuditKind.ATTEMPT_FAILED,
                                             AuditKind.RUN_FINISHED])
        self.assertEqual(result.audit_events[-1].status, "timed_out")
        self.assertEqual(result.state.observations, ())

    def test_planner_timeout_and_invalid_decision_have_terminal_evidence(self):
        clock = [0.0]

        def late(state):
            clock[0] += 2
            return Finish("late")

        for planner, expected in ((late, Status.TIMED_OUT), (lambda state: None, Status.FAILED),
                                  (lambda state: Finish(99), Status.FAILED)):
            clock[0] = 0
            result = run_agent("test", "", planner, local_registry(), audit=True,
                               policy=ExecutionPolicy(run_timeout_seconds=1), clock=lambda: clock[0])
            self.assertEqual(result.status, expected)
            self.assertEqual(kinds(result), [AuditKind.RUN_STARTED, AuditKind.PLANNER_REQUESTED,
                                            AuditKind.RUN_FINISHED])

    def test_maximum_event_count_follows_runtime_budget(self):
        attempts = [0]

        def flaky(text):
            attempts[0] += 1
            if attempts[0] % 3:
                raise TransientToolError()
            return text

        registry = ToolRegistry((Tool("flaky", flaky, ToolPermission.READ_ONLY, retry_safe=True),))
        result = run_agent("test", "", lambda state: Action("flaky", "x"), registry,
                           max_steps=100, policy=ExecutionPolicy(max_attempts=3), audit=True)
        self.assertEqual(result.status, Status.BUDGET_EXHAUSTED)
        self.assertEqual(attempts[0], 300)
        self.assertEqual(len(result.audit_events), 1102)
        self.assertEqual(result.audit_events[-1].decision, 100)
        self.assertEqual(result.audit_events[-1].sequence, 1102)

    def test_invalid_audit_flag_fails_before_planning(self):
        calls = []
        for value in (1, None, "true"):
            with self.assertRaises(ValueError):
                run_agent("test", "", lambda state: calls.append(state) or Finish("ok"), local_registry(), audit=value)
        self.assertEqual(calls, [])

    def test_cli_opt_in_json_only(self):
        for flags in ([], ["--audit"]):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main(["count words", "one two", *flags]), 0)
            payload = json.loads(output.getvalue())
            self.assertEqual(payload["output"], "2")
            self.assertEqual("audit_events" in payload, bool(flags))
            if flags:
                self.assertEqual(payload["audit_events"][-1]["status"], "completed")
                self.assertNotIn("one two", json.dumps(payload["audit_events"]))
