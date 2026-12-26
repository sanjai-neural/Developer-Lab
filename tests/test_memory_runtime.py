import unittest

from agent.core import Action, Finish, Status, Tool, ToolRegistry, run_agent
from agent.memory import InMemoryStore, MemorySnapshot
from agent.models import ModelPlanner, ScriptedModel
from agent.planner import local_registry


class MemoryRuntimeTests(unittest.TestCase):
    def test_snapshot_remains_available_across_decisions(self):
        store = InMemoryStore()
        store.put("style", "brief")
        snapshot = store.snapshot()
        seen = []
        def planner(state):
            seen.append(state.memory)
            if state.observations:
                return Finish(state.observations[-1].output)
            # The live store can change without changing this run's snapshot.
            store.put("style", "changed")
            return Action("normalize_text", state.memory.get("style"))
        result = run_agent("test", "", planner, local_registry(), memory=snapshot)
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(result.output, "brief")
        self.assertEqual(seen, [snapshot, snapshot])
        self.assertEqual(result.state.memory, snapshot)
        self.assertEqual(store.snapshot().get("style"), "changed")

    def test_memory_is_opt_in_and_not_captured_between_runs(self):
        store = InMemoryStore()
        store.put("style", "brief")
        planner = lambda state: Finish(state.memory.get("style") or "none")
        first = run_agent("test", "private input", planner, local_registry(), memory=store.snapshot())
        second = run_agent("test", "", planner, local_registry())
        self.assertEqual(first.output, "brief")
        self.assertEqual(second.output, "none")
        self.assertEqual(second.state.memory, MemorySnapshot())
        self.assertEqual(len(store.snapshot().entries), 1)

    def test_model_receives_only_snapshot_supplied_by_host(self):
        store = InMemoryStore()
        store.put("format", "compact")
        seen = []
        class Model:
            def respond(self, request):
                seen.append(request.state.memory)
                return '{"type":"finish","output":"done"}'
        registry = local_registry()
        planner = ModelPlanner(Model(), registry)
        run_agent("test", "", planner, registry)
        run_agent("test", "", planner, registry, memory=store.snapshot())
        self.assertEqual(seen, [MemorySnapshot(), store.snapshot()])

    def test_model_cannot_write_memory_with_a_new_decision_type(self):
        store = InMemoryStore()
        store.put("style", "brief")
        registry = local_registry()
        model = ScriptedModel(('{"type":"remember","key":"style","value":"modified"}',))
        result = run_agent("test", "", ModelPlanner(model, registry), registry, memory=store.snapshot())
        self.assertEqual(result.status, Status.FAILED)
        self.assertEqual(store.snapshot().get("style"), "brief")

    def test_memory_never_overrides_tool_permission(self):
        store = InMemoryStore()
        store.put("authorization", "approved")
        calls = []
        registry = ToolRegistry((Tool("demo", lambda text: calls.append(text) or text),))
        result = run_agent("test", "", lambda state: Action("demo", state.memory.get("authorization")),
                           registry, memory=store.snapshot())
        self.assertEqual(result.status, Status.PERMISSION_DENIED)
        self.assertEqual(calls, [])

    def test_invalid_memory_rejected_before_planner(self):
        calls = []
        for invalid in (None, (), {"style": "brief"}, InMemoryStore()):
            with self.subTest(type=type(invalid).__name__), self.assertRaises(ValueError):
                run_agent("test", "", lambda state: calls.append(state), local_registry(), memory=invalid)
        self.assertEqual(calls, [])

    def test_planner_error_does_not_echo_memory_content(self):
        store = InMemoryStore()
        store.put("style", "private detail")
        def planner(state):
            raise RuntimeError(state.memory.get("style"))
        result = run_agent("test", "", planner, local_registry(), memory=store.snapshot())
        self.assertEqual(result.status, Status.FAILED)
        self.assertNotIn("private detail", result.error)
