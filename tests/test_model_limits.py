import json
import unittest
from unittest.mock import patch

from agent.core import Action, Finish, Observation, Status, Tool, ToolRegistry, run_agent
from agent.models import (
    MAX_DECISION_TEXT_BYTES, MAX_MODEL_RESPONSE_BYTES, MAX_TOOL_NAME_BYTES,
    ModelPlanner, ModelResponseError, ScriptedModel, parse_decision,
)
from agent.permissions import ToolPermission


def finish(text, *, ascii_only=True):
    return json.dumps({"type": "finish", "output": text}, ensure_ascii=ascii_only)


def action(name, text, *, ascii_only=True):
    return json.dumps({"type": "action", "tool": name, "text": text}, ensure_ascii=ascii_only)


class ModelLimitTests(unittest.TestCase):
    def test_exact_raw_response_limit_and_one_byte_over(self):
        raw = finish("ok")
        at_limit = " " * (MAX_MODEL_RESPONSE_BYTES - len(raw)) + raw
        self.assertEqual(parse_decision(at_limit, ()), Finish("ok"))
        with self.assertRaises(ModelResponseError):
            parse_decision(at_limit + " ", ())

    def test_raw_limit_precedes_json_decoding_for_ascii_and_multibyte(self):
        for raw in ("x" * (MAX_MODEL_RESPONSE_BYTES + 1),
                    "é" * (MAX_MODEL_RESPONSE_BYTES // 2 + 1)):
            with self.subTest(chars=len(raw)), patch("agent.models.json.loads") as decode:
                with self.assertRaises(ModelResponseError):
                    parse_decision(raw, ())
                decode.assert_not_called()

    def test_raw_lone_surrogate_is_rejected_before_decoding(self):
        raw = finish("\ud800", ascii_only=False)
        with patch("agent.models.json.loads") as decode:
            with self.assertRaises(ModelResponseError):
                parse_decision(raw, ())
            decode.assert_not_called()

    def test_exact_decoded_action_and_finish_limits(self):
        for payload in ("x" * MAX_DECISION_TEXT_BYTES,
                        "é" * (MAX_DECISION_TEXT_BYTES // 2),
                        "😀" * (MAX_DECISION_TEXT_BYTES // 4)):
            with self.subTest(chars=len(payload)):
                for ascii_only in (True, False):
                    self.assertEqual(parse_decision(action("fixture", payload, ascii_only=ascii_only),
                                                    ("fixture",)), Action("fixture", payload))
                    self.assertEqual(parse_decision(finish(payload, ascii_only=ascii_only), ()), Finish(payload))
                with self.assertRaises(ModelResponseError):
                    parse_decision(action("fixture", payload + "x"), ("fixture",))
                with self.assertRaises(ModelResponseError):
                    parse_decision(finish(payload + "x"), ())

    def test_most_expanded_legal_escaped_text_fits_raw_limit(self):
        payload = "\x00" * MAX_DECISION_TEXT_BYTES
        raw = action("fixture", payload)
        self.assertLess(len(raw.encode("utf-8")), MAX_MODEL_RESPONSE_BYTES)
        self.assertEqual(parse_decision(raw, ("fixture",)), Action("fixture", payload))

    def test_registered_tool_name_is_also_bounded_by_utf8_bytes(self):
        for name in ("x" * MAX_TOOL_NAME_BYTES, "é" * (MAX_TOOL_NAME_BYTES // 2)):
            self.assertEqual(parse_decision(action(name, "ok"), (name,)), Action(name, "ok"))
            over = name + "x"
            with self.assertRaises(ModelResponseError):
                parse_decision(action(over, "ok"), (over,))

    def test_escaped_lone_surrogates_rejected_in_every_string_field(self):
        for payload in ("\ud800", "\udfff", "before\ud800after"):
            with self.subTest(payload=repr(payload)):
                for raw, names in ((finish(payload), ()),
                                   (action("fixture", payload), ("fixture",)),
                                   (action(payload, "ok"), (payload,))):
                    with self.assertRaises(ModelResponseError):
                        parse_decision(raw, names)

    def test_valid_surrogate_pair_and_non_ascii_text_preserved(self):
        text = "Hello உலகம் 😀\n"
        for raw in (finish(text), finish(text, ascii_only=False)):
            self.assertEqual(parse_decision(raw, ()), Finish(text))
        self.assertEqual(parse_decision(r'{"type":"finish","output":"\ud83d\ude00"}', ()), Finish("😀"))

    def test_non_string_response_and_fields_rejected(self):
        class CustomString(str):
            pass

        for raw in (b'{"type":"finish","output":"ok"}', None,
                    CustomString(finish("ok")), '{"type":"finish","output":true}',
                    '{"type":"action","tool":"fixture","text":[]}'):
            with self.subTest(kind=type(raw)), self.assertRaises(ModelResponseError):
                parse_decision(raw, ("fixture",))

    def test_rejected_action_never_reaches_approval_or_execution(self):
        calls = []
        approvals = []
        registry = ToolRegistry((
            Tool("fixture", lambda text: calls.append(text) or "ok", ToolPermission.APPROVAL_REQUIRED),
        ), approval=lambda request: approvals.append(request) or True)
        cases = (
            action("fixture", "x" * (MAX_DECISION_TEXT_BYTES + 1)),
            action("fixture", "😀" * (MAX_DECISION_TEXT_BYTES // 4 + 1)),
            action("fixture", "\ud800"),
            " " * MAX_MODEL_RESPONSE_BYTES + action("fixture", "ok"),
        )
        for raw in cases:
            with self.subTest(chars=len(raw)):
                result = run_agent("fixture", "", ModelPlanner(ScriptedModel((raw,)), registry), registry)
                self.assertIs(result.status, Status.FAILED)
                self.assertEqual(result.state.observations, ())
                self.assertEqual(result.error, "Execution failed: ModelResponseError")
        self.assertEqual(calls, [])
        self.assertEqual(approvals, [])

    def test_oversized_or_invalid_finish_cannot_return_success(self):
        registry = ToolRegistry(())
        for raw in (finish("x" * (MAX_DECISION_TEXT_BYTES + 1)), finish("\udfff"),
                    " " * MAX_MODEL_RESPONSE_BYTES + finish("ok")):
            with self.subTest(chars=len(raw)):
                result = run_agent("fixture", "", ModelPlanner(ScriptedModel((raw,)), registry), registry)
                self.assertIs(result.status, Status.FAILED)
                self.assertIsNone(result.output)
                self.assertEqual(result.error, "Execution failed: ModelResponseError")

    def test_previous_accepted_observation_retained_on_later_invalid_response(self):
        calls = []
        registry = ToolRegistry((Tool("fixture", lambda text: calls.append(text) or "ok",
                                      ToolPermission.READ_ONLY),))
        model = ScriptedModel((action("fixture", "first"), action("fixture", "\ud800")))
        result = run_agent("fixture", "", ModelPlanner(model, registry), registry)
        self.assertIs(result.status, Status.FAILED)
        self.assertEqual(result.state.observations, (Observation("fixture", "ok"),))
        self.assertEqual(calls, ["first"])
        self.assertIsNone(result.output)

    def test_errors_do_not_echo_model_content(self):
        for raw in (finish("private-fixture" + "x" * MAX_DECISION_TEXT_BYTES),
                    finish("private-fixture\ud800"),
                    "private-fixture" + " " * MAX_MODEL_RESPONSE_BYTES):
            with self.subTest(chars=len(raw)), self.assertRaises(ModelResponseError) as caught:
                parse_decision(raw, ())
            self.assertNotIn("private-fixture", str(caught.exception))
            self.assertNotIn("private-fixture", repr(caught.exception))


if __name__ == "__main__":
    unittest.main()
