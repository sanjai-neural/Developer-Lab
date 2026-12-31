import contextlib
import io
import json
import unittest
from unittest.mock import patch

from agent.core import Observation, State, Status
from agent.models import ModelRequest
from agent.permissions import ApprovalRequest
from examples import incident_triage as demo


class IncidentDemoTests(unittest.TestCase):
    def test_default_stops_before_read_or_summary(self):
        with patch.object(demo, "read_fixture", wraps=demo.read_fixture) as read:
            with patch.object(demo, "summarize_alerts", wraps=demo.summarize_alerts) as summary:
                result = demo.run_demo()
        self.assertEqual(result.status, Status.APPROVAL_REQUIRED)
        self.assertIsNone(result.output)
        self.assertEqual(result.state.observations, ())
        read.assert_not_called()
        summary.assert_not_called()

    def test_decline_checks_exact_request_without_reading(self):
        requests = []
        with patch.object(demo, "read_fixture", wraps=demo.read_fixture) as read:
            result = demo.run_demo(approval=lambda r: requests.append(r) or False)
        self.assertEqual(requests, [ApprovalRequest(demo.READ_TOOL, demo.FIXTURE)])
        self.assertEqual(result.status, Status.PERMISSION_DENIED)
        read.assert_not_called()

    def test_approved_run_uses_actual_outputs(self):
        requests = []
        def approve(request):
            requests.append(request)
            return demo.approve_demo_fixture(request)
        with patch.object(demo, "read_fixture", wraps=demo.read_fixture) as read:
            with patch.object(demo, "summarize_alerts", wraps=demo.summarize_alerts) as summary:
                result = demo.run_demo(approval=approve)
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(requests, [ApprovalRequest(demo.READ_TOOL, demo.FIXTURE)])
        read.assert_called_once_with(demo.FIXTURE)
        summary.assert_called_once_with(result.state.observations[0].output)
        self.assertEqual(tuple(o.tool for o in result.state.observations),
                         (demo.READ_TOOL, demo.REPORT_TOOL))
        self.assertEqual(result.output, result.state.observations[-1].output)
        self.assertEqual(json.loads(result.output), {
            "event_count": 6,
            "by_severity": {"critical": 1, "high": 2, "warning": 2, "info": 1},
            "by_service": {"api": 2, "worker": 2, "database": 2},
            "human_review_candidates": ["api", "worker"],
        })

    def test_report_changes_when_fixture_changes(self):
        with patch.object(demo, "_ALERTS", (("database", "high"),)):
            result = demo.run_demo(approval=demo.approve_demo_fixture)
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(json.loads(result.output), {
            "event_count": 1,
            "by_severity": {"critical": 0, "high": 1, "warning": 0, "info": 0},
            "by_service": {"database": 1}, "human_review_candidates": ["database"],
        })

    def test_approval_is_scoped_and_not_retained(self):
        self.assertFalse(demo.approve_demo_fixture(ApprovalRequest(demo.READ_TOOL, "other")))
        self.assertFalse(demo.approve_demo_fixture(ApprovalRequest(demo.REPORT_TOOL, demo.FIXTURE)))
        self.assertEqual(demo.run_demo(approval=demo.approve_demo_fixture).status, Status.COMPLETED)
        self.assertEqual(demo.run_demo().status, Status.APPROVAL_REQUIRED)

    def test_bad_fixture_alias_and_invalid_report_input_are_rejected(self):
        with self.assertRaises(ValueError):
            demo.read_fixture("other")
        for payload in ('{}', '[{}]', '[{"service":"outside","severity":"high"}]',
                        '[{"service":"api","severity":"other"}]',
                        '[{"service":"api","severity":[]}]', 'x' * 8193,
                        json.dumps([{"service": "api", "severity": "info"}] * 33)):
            with self.subTest(payload=payload[:90]), self.assertRaises(ValueError):
                demo.summarize_alerts(payload)

    def test_corrupt_fixture_is_not_reported_as_success(self):
        with patch.object(demo, "read_fixture", return_value='{"invalid":true}'):
            result = demo.run_demo(approval=demo.approve_demo_fixture)
        self.assertEqual(result.status, Status.FAILED)
        self.assertIsNone(result.output)
        self.assertEqual(tuple(o.tool for o in result.state.observations), (demo.READ_TOOL,))

    def test_adapter_rejects_unexpected_history(self):
        request = ModelRequest(State(demo.GOAL, demo.FIXTURE,
                                    (Observation(demo.REPORT_TOOL, "{}"),)),
                               (demo.READ_TOOL, demo.REPORT_TOOL))
        with self.assertRaises(ValueError):
            demo.IncidentDemoAdapter().respond(request)

    def test_cli_requires_explicit_flag_and_emits_report_only_on_success(self):
        for args, status, exit_code in (([], "approval_required", 1),
                                        (["--approve-fixture"], "completed", 0)):
            stdout = io.StringIO()
            with self.subTest(args=args), contextlib.redirect_stdout(stdout):
                self.assertEqual(demo.main(args), exit_code)
            output = json.loads(stdout.getvalue())
            self.assertEqual(output["status"], status)
            if exit_code:
                self.assertIsNone(output["report"])
                self.assertEqual(output["tools"], [])
            else:
                self.assertEqual(output["report"]["event_count"], 6)
                self.assertEqual(output["tools"], [demo.READ_TOOL, demo.REPORT_TOOL])
