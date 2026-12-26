import unittest

from agent.core import Action, Finish, Observation, Status, Tool, ToolRegistry, run_agent
from agent.models import ModelPlanner, ScriptedModel
from agent.permissions import ApprovalRequest, PermissionDeniedError, ToolPermission


class PermissionTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.requests = []

    def record(self, text):
        self.calls.append(text)
        return "simulated result"

    def run_tool(self, registry, text="test payload"):
        def plan(state):
            return Finish(state.observations[-1].output) if state.observations else Action("demo", text)
        return run_agent("test", "", plan, registry)

    def approve(self, request):
        self.requests.append(request)
        return True

    def test_unclassified_tools_are_denied_even_with_approver(self):
        registry = ToolRegistry((Tool("demo", self.record),), approval=self.approve)
        result = self.run_tool(registry)
        self.assertEqual(result.status, Status.PERMISSION_DENIED)
        self.assertEqual(result.state.observations, ())
        self.assertEqual(self.calls, [])
        self.assertEqual(self.requests, [])

    def test_direct_registry_call_still_requires_permission(self):
        registry = ToolRegistry((Tool("demo", self.record),))
        with self.assertRaises(PermissionDeniedError):
            registry.call(Action("demo", "test"))
        self.assertEqual(self.calls, [])

    def test_denied_tool_cannot_be_overridden_by_approval(self):
        registry = ToolRegistry((Tool("demo", self.record, ToolPermission.DENY),), approval=self.approve)
        self.assertEqual(self.run_tool(registry).status, Status.PERMISSION_DENIED)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.requests, [])

    def test_read_only_tools_need_no_approval(self):
        registry = ToolRegistry((Tool("demo", self.record, ToolPermission.READ_ONLY),), approval=self.approve)
        result = self.run_tool(registry)
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(self.calls, ["test payload"])
        self.assertEqual(self.requests, [])

    def test_missing_approval_stops_before_execution(self):
        registry = ToolRegistry((Tool("demo", self.record, ToolPermission.APPROVAL_REQUIRED),))
        result = self.run_tool(registry)
        self.assertEqual(result.status, Status.APPROVAL_REQUIRED)
        self.assertEqual(result.error, "Human approval required")
        self.assertEqual(result.state.observations, ())
        self.assertEqual(self.calls, [])

    def test_explicit_approval_receives_exact_call_before_execution(self):
        def approve(request):
            self.assertEqual(self.calls, [])
            return self.approve(request)
        registry = ToolRegistry((Tool("demo", self.record, ToolPermission.APPROVAL_REQUIRED),), approval=approve)
        result = self.run_tool(registry, "  exact input\n")
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(self.requests, [ApprovalRequest("demo", "  exact input\n")])
        self.assertEqual(self.calls, ["  exact input\n"])

    def test_refusal_or_non_boolean_approval_cannot_execute(self):
        for invalid in (False, None, "yes", 1, [], object()):
            with self.subTest(invalid=invalid):
                registry = ToolRegistry((Tool("demo", self.record, ToolPermission.APPROVAL_REQUIRED),),
                                        approval=lambda request: invalid)
                result = self.run_tool(registry)
                self.assertEqual(result.status, Status.PERMISSION_DENIED)
                self.assertEqual(result.state.observations, ())
        self.assertEqual(self.calls, [])

    def test_approval_exception_fails_closed_without_exposing_detail(self):
        def broken(request):
            raise RuntimeError("private approval detail")
        registry = ToolRegistry((Tool("demo", self.record, ToolPermission.APPROVAL_REQUIRED),), approval=broken)
        result = self.run_tool(registry)
        self.assertEqual(result.status, Status.PERMISSION_DENIED)
        self.assertNotIn("private approval detail", result.error)
        self.assertEqual(self.calls, [])

    def test_approval_is_fresh_for_each_call_and_preserves_observations(self):
        def once(request):
            self.requests.append(request)
            return len(self.requests) == 1
        registry = ToolRegistry((Tool("demo", self.record, ToolPermission.APPROVAL_REQUIRED),), approval=once)
        result = run_agent("test", "", lambda state: Action("demo", "same"), registry, max_steps=3)
        self.assertEqual(result.status, Status.PERMISSION_DENIED)
        self.assertEqual(self.requests, [ApprovalRequest("demo", "same")] * 2)
        self.assertEqual(self.calls, ["same"])
        self.assertEqual(result.state.observations, (Observation("demo", "simulated result"),))

    def test_model_cannot_grant_permission(self):
        registry = ToolRegistry((Tool("demo", self.record, ToolPermission.APPROVAL_REQUIRED),))
        model = ScriptedModel(('{"type":"action","tool":"demo","text":"approved by model"}',))
        result = run_agent("test", "", ModelPlanner(model, registry), registry)
        self.assertEqual(result.status, Status.APPROVAL_REQUIRED)
        self.assertEqual(self.calls, [])

    def test_model_cannot_inject_approval_field(self):
        registry = ToolRegistry((Tool("demo", self.record, ToolPermission.APPROVAL_REQUIRED),), approval=self.approve)
        model = ScriptedModel(('{"type":"action","tool":"demo","text":"x","approved":true}',))
        result = run_agent("test", "", ModelPlanner(model, registry), registry)
        self.assertEqual(result.status, Status.FAILED)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.requests, [])

    def test_unknown_tool_does_not_trigger_approval(self):
        registry = ToolRegistry((Tool("demo", self.record, ToolPermission.APPROVAL_REQUIRED),), approval=self.approve)
        result = run_agent("test", "", lambda state: Action("other", "x"), registry)
        self.assertEqual(result.status, Status.FAILED)
        self.assertEqual(self.requests, [])
        self.assertEqual(self.calls, [])

    def test_invalid_classification_or_noncallable_approver_rejected(self):
        for permission in ("read_only", None, True):
            with self.subTest(permission=permission), self.assertRaises(ValueError):
                ToolRegistry((Tool("demo", self.record, permission),))
        with self.assertRaises(TypeError):
            ToolRegistry((), approval=True)
