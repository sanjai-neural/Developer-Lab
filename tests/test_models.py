import unittest

from agent.core import Action, Finish, Observation, State, Status, Tool, ToolRegistry, run_agent
from agent.models import ModelPlanner, ModelRequest, ModelResponseError, ScriptedModel, parse_decision
from agent.planner import local_registry
from agent.permissions import ToolPermission


class ModelTests(unittest.TestCase):
    def test_model_planner_completes_workflow(self):
        registry = local_registry()
        model = ScriptedModel((
            '{"type":"action","tool":"normalize_text","text":"  hello   world "}',
            '{"type":"action","tool":"word_count","text":"hello world"}',
            '{"type":"finish","output":"2"}',
        ))
        result = run_agent("normalize and count", "  hello   world ", ModelPlanner(model, registry),
                           registry, max_steps=3)
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(result.output, "2")
        self.assertEqual(result.state.observations, (
            Observation("normalize_text", "hello world"), Observation("word_count", "2"),
        ))

    def test_model_request_receives_current_state_and_names(self):
        requests = []

        class RecordingModel:
            def respond(self, request):
                requests.append(request)
                if not request.state.observations:
                    return '{"type":"action","tool":"word_count","text":"hello world"}'
                return '{"type":"finish","output":"2"}'

        registry = local_registry()
        result = run_agent("count", "hello world", ModelPlanner(RecordingModel(), registry), registry)
        self.assertEqual(result.status, Status.COMPLETED)
        names = ("normalize_text", "word_count")
        self.assertEqual(requests, [
            ModelRequest(State("count", "hello world"), names),
            ModelRequest(State("count", "hello world", (Observation("word_count", "2"),)), names),
        ])

    def test_valid_decision_shapes(self):
        self.assertEqual(parse_decision('{"type":"action","tool":"test","text":""}', ("test",)),
                         Action("test", ""))
        self.assertEqual(parse_decision('{"type":"finish","output":""}', ()), Finish(""))

    def test_malformed_or_ambiguous_responses_fail_closed(self):
        responses = (
            '',
            'not JSON',
            '[]',
            'null',
            '{"type":"action","tool":"test","text":"x","extra":true}',
            '{"type":"action","tool":"test"}',
            '{"type":"action","tool":"test","text":42}',
            '{"type":"action","tool":false,"text":"x"}',
            '{"type":"action","tool":"test","text":NaN}',
            '{"type":"action","tool":"test","text": Infinity}',
            '{"type":"action","tool":"test","text": -Infinity}',
            '{"type":"action","tool":"other","text":"x"}',
            '{"type":"action","tool":"other","tool":"test","text":"x"}',
            '{"type":"finish","output":"x","output":"y"}',
            '{"type":"finish","output":null}',
            '{"type":"finish","output":"x","tool":"test"}',
            '{"type":"unknown"}',
            '{"type":"finish","output":"x"} {"type":"finish","output":"y"}',
            '~~~json\n{"type":"finish","output":"x"}\n~~~',
            42,
        )
        calls = []
        registry = ToolRegistry((Tool("test", lambda text: calls.append(text) or text, ToolPermission.READ_ONLY),))
        for response in responses:
            with self.subTest(response=response):
                model = ScriptedModel((response,))
                result = run_agent("test", "", ModelPlanner(model, registry), registry)
                self.assertEqual(result.status, Status.FAILED)
                self.assertEqual(result.state.observations, ())
                self.assertEqual(result.error, "Execution failed: ModelResponseError")
        self.assertEqual(calls, [])

    def test_scripted_responses_exhausted(self):
        registry = local_registry()
        result = run_agent("test", "", ModelPlanner(ScriptedModel(()), registry), registry)
        self.assertEqual(result.status, Status.FAILED)
        self.assertEqual(result.error, "Execution failed: ModelResponseError")

    def test_budget_limits_model_and_tool_calls(self):
        requests = []

        class LoopModel:
            def respond(self, request):
                requests.append(request)
                return '{"type":"action","tool":"word_count","text":"hello"}'

        registry = local_registry()
        result = run_agent("loop", "", ModelPlanner(LoopModel(), registry), registry, max_steps=2)
        self.assertEqual(result.status, Status.BUDGET_EXHAUSTED)
        self.assertEqual(len(requests), 2)
        self.assertEqual(len(result.state.observations), 2)

    def test_runtime_registry_remains_authoritative(self):
        planner_registry = local_registry()
        model = ScriptedModel(('{"type":"action","tool":"word_count","text":"hello"}',))
        result = run_agent("test", "", ModelPlanner(model, planner_registry), ToolRegistry(()))
        self.assertEqual(result.status, Status.FAILED)
        self.assertEqual(result.state.observations, ())

    def test_adapter_failure_does_not_leak_details(self):
        class BrokenModel:
            def respond(self, request):
                raise RuntimeError("sensitive adapter detail")

        registry = local_registry()
        result = run_agent("test", "", ModelPlanner(BrokenModel(), registry), registry)
        self.assertEqual(result.error, "Execution failed: RuntimeError")
        self.assertEqual(result.status, Status.FAILED)

    def test_parse_error_never_echoes_response(self):
        with self.assertRaises(ModelResponseError) as caught:
            parse_decision("sensitive malformed input", ())
        self.assertNotIn("sensitive", str(caught.exception))
