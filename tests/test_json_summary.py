import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from tools.json_summary import main, summarize


class SummaryTests(unittest.TestCase):
    def test_object(self):
        self.assertEqual(summarize({"a": 1}), {"type": "object", "count": 1})

    def test_array(self):
        self.assertEqual(summarize([]), {"type": "array", "count": 0})

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.json"
            path.write_text("[1,2]", encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([str(path)]), 0)
            self.assertEqual(json.loads(output.getvalue()), {"type": "array", "count": 2})

    def test_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text("{", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main([str(path)]), 1)

    def test_nonstandard_constants(self):
        for token in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(token=token), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "bad.json"
                path.write_text('{"value": ' + token + '}', encoding="utf-8")
                error = io.StringIO()
                with contextlib.redirect_stderr(error):
                    self.assertEqual(main([str(path)]), 1)
                self.assertIn("Non-standard JSON constant", error.getvalue())
