import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone, tzinfo

from agent.core import Action, Finish, Status, Tool, ToolRegistry
from agent.execution import ExecutionPolicy, TransientToolError
from agent.permissions import ApprovalRequest, ToolPermission
from agent.planner import local_registry, offline_planner
from agent.scheduling import ScheduledTask, TaskScheduler


NOW = datetime(2030, 1, 1, 12, tzinfo=timezone.utc)


def task(task_id, due_at=NOW, **overrides):
    fields = dict(goal="count words", input_text="one two", planner=offline_planner)
    fields.update(overrides)
    return ScheduledTask(task_id, due_at, **fields)


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.scheduler = TaskScheduler(local_registry())

    def test_explicit_tick_only_runs_due_tasks_at_boundary(self):
        calls = []
        self.scheduler.schedule(task("note", planner=lambda state: calls.append(state.input_text) or Finish("ok")))
        self.assertEqual(calls, [])
        self.assertEqual(self.scheduler.run_due(NOW - timedelta(microseconds=1)), ())
        self.assertEqual(calls, [])
        runs = self.scheduler.run_due(NOW)
        self.assertEqual(calls, ["one two"])
        self.assertEqual(runs[0].task_id, "note")
        self.assertEqual(runs[0].due_at, NOW)
        self.assertEqual(runs[0].result.status, Status.COMPLETED)
        self.assertEqual(runs[0].result.output, "ok")
        self.assertEqual(self.scheduler.run_due(NOW + timedelta(days=1)), ())
        self.assertEqual(calls, ["one two"])

    def test_due_order_and_stable_ties_with_batch_limit(self):
        self.scheduler.schedule(task("late", NOW + timedelta(seconds=1)))
        self.scheduler.schedule(task("tie-z"))
        self.scheduler.schedule(task("earlier", NOW - timedelta(seconds=1)))
        self.scheduler.schedule(task("tie-a"))
        self.assertEqual([p.id for p in self.scheduler.pending()], ["earlier", "tie-z", "tie-a", "late"])
        self.assertEqual([r.task_id for r in self.scheduler.run_due(NOW)], ["earlier"])
        self.assertEqual([r.task_id for r in self.scheduler.run_due(NOW, max_tasks=16)], ["tie-z", "tie-a"])
        self.assertEqual([p.id for p in self.scheduler.pending()], ["late"])
        self.assertEqual([r.task_id for r in self.scheduler.run_due(NOW + timedelta(seconds=1))], ["late"])

    def test_offsets_convert_to_same_utc_instant(self):
        offset = timezone(timedelta(hours=5, minutes=30))
        local = NOW.astimezone(offset)
        entry = task("offset", local)
        self.assertEqual(entry.due_at.tzinfo, timezone.utc)
        self.assertEqual(entry.due_at, NOW)
        self.scheduler.schedule(entry)
        self.assertEqual(self.scheduler.run_due(local)[0].result.output, "2")

    def test_different_instants_with_same_local_clock(self):
        earlier = NOW.replace(tzinfo=timezone(timedelta(hours=2)))
        later = NOW.replace(tzinfo=timezone(timedelta(hours=-2)))
        self.scheduler.schedule(task("later", later))
        self.scheduler.schedule(task("earlier", earlier))
        self.assertEqual([r.task_id for r in self.scheduler.run_due(NOW, max_tasks=16)], ["earlier"])
        self.assertEqual([p.id for p in self.scheduler.pending()], ["later"])

    def test_one_shot_uses_existing_offline_runtime(self):
        self.scheduler.schedule(task("note", goal="normalize and count", input_text="  hello   world  "))
        run = self.scheduler.run_due(NOW)[0]
        self.assertEqual(run.result.status, Status.COMPLETED)
        self.assertEqual(run.result.output, "2")
        self.assertEqual([o.tool for o in run.result.state.observations], ["normalize_text", "word_count"])
        self.assertEqual(run.result.state.memory.entries, ())

    def test_cancellation_and_explicit_rescheduling(self):
        self.scheduler.schedule(task("report"))
        self.assertTrue(self.scheduler.cancel("report"))
        self.assertFalse(self.scheduler.cancel("report"))
        self.assertEqual(self.scheduler.run_due(NOW), ())
        self.scheduler.schedule(task("report", NOW + timedelta(seconds=1)))
        self.assertEqual(self.scheduler.run_due(NOW), ())
        self.assertEqual(self.scheduler.run_due(NOW + timedelta(seconds=1))[0].task_id, "report")

    def test_capacity_and_duplicate_do_not_replace_existing_requests(self):
        scheduler = TaskScheduler(local_registry(), capacity=1)
        original = task("first")
        scheduler.schedule(original)
        with self.assertRaisesRegex(ValueError, "already pending"):
            scheduler.schedule(task("first", input_text="replacement"))
        with self.assertRaisesRegex(ValueError, "capacity"):
            scheduler.schedule(task("second"))
        self.assertEqual(scheduler.pending(), (original,))
        self.assertEqual(scheduler.run_due(NOW)[0].result.output, "2")
        scheduler.schedule(task("second"))
        self.assertEqual(len(scheduler.pending()), 1)

    def test_invalid_requests_rejected_at_construction(self):
        class NoOffset(tzinfo):
            def utcoffset(self, dt):
                return None

        checks = (
            lambda: task(""), lambda: task("bad id"), lambda: task("a"*65),
            lambda: task(1), lambda: task("x", NOW.replace(tzinfo=None)),
            lambda: task("x", NOW.replace(tzinfo=NoOffset())),
            lambda: task("x", "2030-01-01"), lambda: task("x", goal=" "),
            lambda: task("x", goal=None), lambda: task("x", input_text=1),
            lambda: task("x", planner=None), lambda: task("x", max_steps=0),
            lambda: task("x", max_steps=101), lambda: task("x", max_steps=True),
            lambda: task("x", policy=None),
        )
        for i, check in enumerate(checks):
            with self.subTest(case=i), self.assertRaises(ValueError):
                check()

    def test_invalid_ticks_and_queue_settings_do_not_remove_tasks(self):
        original = task("first")
        self.scheduler.schedule(original)
        for value in (0, 17, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.scheduler.run_due(NOW, max_tasks=value)
        with self.assertRaises(ValueError):
            self.scheduler.run_due(NOW.replace(tzinfo=None))
        with self.assertRaises(ValueError):
            self.scheduler.schedule("not a task")
        with self.assertRaises(ValueError):
            self.scheduler.cancel("")
        self.assertEqual(self.scheduler.pending(), (original,))
        for capacity in (0, 129, True, 1.5):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TaskScheduler(local_registry(), capacity=capacity)
        with self.assertRaises(TypeError):
            TaskScheduler(None)
        with self.assertRaises(ValueError):
            TaskScheduler(local_registry(), clock=None)

    def test_task_immutable_and_sensitive_fields_not_in_repr(self):
        entry = task("report", goal="private goal", input_text="private input")
        with self.assertRaises(FrozenInstanceError):
            entry.input_text = "other"
        self.assertNotIn("private goal", repr(entry))
        self.assertNotIn("private input", repr(entry))
        self.scheduler.schedule(entry)
        run = self.scheduler.run_due(NOW)[0]
        self.assertNotIn("private input", repr(run))

    def test_approval_and_default_deny_are_not_bypassed(self):
        calls = []
        registry = ToolRegistry((
            Tool("restricted", lambda text: calls.append(text) or text, ToolPermission.APPROVAL_REQUIRED),
            Tool("denied", lambda text: calls.append(text) or text),
        ))
        scheduler = TaskScheduler(registry)
        scheduler.schedule(task("approval", planner=lambda state: Action("restricted", "review this")))
        scheduler.schedule(task("denial", planner=lambda state: Action("denied", "never")))
        runs = scheduler.run_due(NOW, max_tasks=2)
        self.assertEqual([r.result.status for r in runs], [Status.APPROVAL_REQUIRED, Status.PERMISSION_DENIED])
        self.assertEqual(calls, [])
        self.assertEqual(scheduler.pending(), ())
        self.assertEqual(scheduler.run_due(NOW), ())

    def test_approver_receives_exact_request_no_cached_approval(self):
        approvals = []
        calls = []
        registry = ToolRegistry((
            Tool("demo", lambda text: calls.append(text) or text, ToolPermission.APPROVAL_REQUIRED),
        ), approval=lambda request: approvals.append(request) or False)
        scheduler = TaskScheduler(registry)
        for item in ("first", "second"):
            scheduler.schedule(task(item, input_text=item,
                                    planner=lambda state: Action("demo", state.input_text)))
        runs = scheduler.run_due(NOW, max_tasks=2)
        self.assertEqual([r.result.status for r in runs], [Status.PERMISSION_DENIED]*2)
        self.assertEqual(approvals, [ApprovalRequest("demo", "first"), ApprovalRequest("demo", "second")])
        self.assertEqual(calls, [])

    def test_failure_does_not_retry_or_block_an_independent_due_task(self):
        calls = []

        def fail(state):
            calls.append("failed")
            raise RuntimeError("private data")

        self.scheduler.schedule(task("failure", planner=fail))
        self.scheduler.schedule(task("later"))
        runs = self.scheduler.run_due(NOW, max_tasks=2)
        self.assertEqual([r.result.status for r in runs], [Status.FAILED, Status.COMPLETED])
        self.assertEqual(runs[0].result.error, "Execution failed: RuntimeError")
        self.assertEqual(calls, ["failed"])
        self.assertEqual(self.scheduler.run_due(NOW), ())

    def test_per_task_budget_passed_to_runtime(self):
        self.scheduler.schedule(task("bounded", goal="normalize and count", max_steps=1))
        run = self.scheduler.run_due(NOW)[0]
        self.assertEqual(run.result.status, Status.BUDGET_EXHAUSTED)
        self.assertEqual(len(run.result.state.observations), 1)
        self.assertEqual(self.scheduler.pending(), ())

    def test_opt_in_safe_retries_remain_per_run(self):
        attempts = []

        def flaky(text):
            attempts.append(text)
            if len(attempts) == 1:
                raise TransientToolError()
            return text

        registry = ToolRegistry((Tool("echo", flaky, ToolPermission.READ_ONLY, retry_safe=True),))
        scheduler = TaskScheduler(registry)
        scheduler.schedule(task("retry", planner=lambda state:
                                Finish(state.observations[-1].output) if state.observations
                                else Action("echo", state.input_text),
                                policy=ExecutionPolicy(max_attempts=2)))
        run = scheduler.run_due(NOW)[0]
        self.assertEqual(run.result.status, Status.COMPLETED)
        self.assertEqual(attempts, ["one two", "one two"])
        self.assertEqual(len(run.result.state.observations), 1)
        self.assertEqual(scheduler.run_due(NOW), ())

    def test_cooperative_timeout_does_not_replay_or_start_future_tasks(self):
        elapsed = [0.0]
        calls = []

        def slow(text):
            elapsed[0] += 2
            calls.append(text)
            return "late"

        registry = ToolRegistry((Tool("slow", slow, ToolPermission.READ_ONLY),))
        scheduler = TaskScheduler(registry, clock=lambda: elapsed[0])
        scheduler.schedule(task("slow", planner=lambda state: Action("slow", state.input_text),
                                policy=ExecutionPolicy(tool_timeout_seconds=1)))
        scheduler.schedule(task("future", NOW + timedelta(seconds=1),
                                planner=lambda state: Finish("future")))
        run = scheduler.run_due(NOW, max_tasks=2)[0]
        self.assertEqual(run.result.status, Status.TIMED_OUT)
        self.assertEqual(run.result.state.observations, ())
        self.assertEqual(calls, ["one two"])
        self.assertEqual([p.id for p in scheduler.pending()], ["future"])
        self.assertEqual(scheduler.run_due(NOW), ())
        self.assertEqual(scheduler.run_due(NOW + timedelta(seconds=1))[0].result.output, "future")

    def test_reentrant_tick_and_mutation_fail_without_losing_other_tasks(self):
        def reenter(state):
            with self.assertRaises(RuntimeError):
                self.scheduler.run_due(NOW)
            with self.assertRaises(RuntimeError):
                self.scheduler.cancel("later")
            with self.assertRaises(RuntimeError):
                self.scheduler.schedule(task("extra"))
            return Finish("ok")

        self.scheduler.schedule(task("first", planner=reenter))
        self.scheduler.schedule(task("later"))
        run = self.scheduler.run_due(NOW)[0]
        self.assertEqual(run.result.status, Status.COMPLETED)
        self.assertEqual([p.id for p in self.scheduler.pending()], ["later"])
        self.assertEqual(self.scheduler.run_due(NOW)[0].task_id, "later")

    def test_interrupted_tick_does_not_replay_attempted_task(self):
        def interrupt(state):
            raise KeyboardInterrupt()

        self.scheduler.schedule(task("interrupted", planner=interrupt))
        self.scheduler.schedule(task("later"))
        with self.assertRaises(KeyboardInterrupt):
            self.scheduler.run_due(NOW, max_tasks=2)
        self.assertEqual([p.id for p in self.scheduler.pending()], ["later"])
        self.assertEqual(self.scheduler.run_due(NOW)[0].task_id, "later")

    def test_scheduler_instances_do_not_share_tasks(self):
        another = TaskScheduler(local_registry())
        self.scheduler.schedule(task("report"))
        self.assertEqual(another.pending(), ())
        self.assertEqual(another.run_due(NOW), ())
        self.assertEqual(self.scheduler.run_due(NOW)[0].task_id, "report")
