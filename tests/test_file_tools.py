import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent.core import Action, Finish, Status, ToolRegistry, run_agent
from agent.execution import ExecutionPolicy
from agent.file_tools import FileReadError, _supported, restricted_file_tool
from agent.models import ModelPlanner, ScriptedModel
from agent.permissions import ApprovalRequest, ApprovalRequiredError, PermissionDeniedError, ToolPermission
from agent.planner import local_registry
from agent.planning import SequentialPlanner


TOOL_NAME = "read_scoped_text"


class ScopeConfigurationTests(unittest.TestCase):
    def test_default_registry_does_not_expose_file_access(self):
        self.assertNotIn(TOOL_NAME, local_registry().names)

    def test_invalid_configuration_fails_before_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            invalid = (
                (), ["note.txt"], ("note.txt", "note.txt"), (None,),
                ("../note.txt",), ("/note.txt",), ("a//b",), ("a/./b",),
                ("a/../b",), (".env",), (".git/config",), ("a\\b",),
                ("a\x00b",), ("a b",), ("x" * 129,), ("/".join(["a"] * 17),),
                ("/".join(["a" * 128] * 5),),
                tuple(f"file{i}" for i in range(129)),
            )
            with patch("agent.file_tools.os.open") as opened:
                for paths in invalid:
                    with self.subTest(paths=paths), self.assertRaises(ValueError):
                        with restricted_file_tool(root, paths):
                            self.fail("Invalid scope was opened")
                for max_bytes in (True, 0, -1, 1.5, 1048577):
                    with self.subTest(max_bytes=max_bytes), self.assertRaises(ValueError):
                        with restricted_file_tool(root, ("note.txt",), max_bytes=max_bytes):
                            self.fail("Invalid byte limit was accepted")
                for bad_root in (Path("relative"), Path(root.anchor)):
                    with self.subTest(root=bad_root), self.assertRaises(ValueError):
                        with restricted_file_tool(bad_root, ("note.txt",)):
                            self.fail("Invalid root was opened")
                opened.assert_not_called()

    def test_unsupported_platform_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("agent.file_tools._supported", return_value=False), patch("agent.file_tools.os.open") as opened:
                with self.assertRaisesRegex(FileReadError, "unavailable"):
                    with restricted_file_tool(Path(tmp), ("note.txt",)):
                        self.fail("Unsafe fallback")
                opened.assert_not_called()


@unittest.skipUnless(_supported(), "Requires secure POSIX directory-relative opens")
class ScopedFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.parent = Path(self.tmp.name)
        self.root = self.parent / "inputs"
        self.root.mkdir()
        (self.root / "notes").mkdir()
        self.note = self.root / "notes" / "today.txt"
        self.note.write_bytes("hello  உலகம்\n".encode("utf-8"))
        self.outside = self.parent / "outside.txt"
        self.outside.write_text("outside sentinel", encoding="utf-8")
        (self.root / "other.txt").write_text("unlisted sentinel", encoding="utf-8")

    def read(self, path="notes/today.txt", *, paths=("notes/today.txt",), max_bytes=65536):
        with restricted_file_tool(self.root, paths, max_bytes=max_bytes) as tool:
            registry = ToolRegistry((tool,), approval=lambda request: True)
            return registry.call(Action(TOOL_NAME, path))

    def test_read_exact_utf8_bytes(self):
        self.assertEqual(self.read(), "hello  உலகம்\n")

    def test_multiple_exact_paths_and_empty_file(self):
        (self.root / "empty.txt").touch()
        with restricted_file_tool(self.root, ("notes/today.txt", "empty.txt")) as tool:
            registry = ToolRegistry((tool,), approval=lambda request: True)
            self.assertEqual(registry.call(Action(TOOL_NAME, "empty.txt")), "")
            self.assertEqual(registry.call(Action(TOOL_NAME, "notes/today.txt")), "hello  உலகம்\n")

    def test_missing_or_declined_approval_never_reads(self):
        with restricted_file_tool(self.root, ("notes/today.txt",)) as tool:
            self.assertIs(tool.permission, ToolPermission.APPROVAL_REQUIRED)
            self.assertFalse(tool.retry_safe)
            action = Action(TOOL_NAME, "notes/today.txt")
            with patch("agent.file_tools._read") as reader:
                with self.assertRaises(ApprovalRequiredError):
                    ToolRegistry((tool,)).call(action)
                for answer in (False, 1, "yes"):
                    with self.subTest(answer=answer), self.assertRaises(PermissionDeniedError):
                        ToolRegistry((tool,), approval=lambda request: answer).call(action)
                reader.assert_not_called()

    def test_approval_is_exact_and_not_cached(self):
        requests = []

        def approve(request):
            requests.append(request)
            return len(requests) == 1

        with restricted_file_tool(self.root, ("notes/today.txt",)) as tool:
            registry = ToolRegistry((tool,), approval=approve)
            action = Action(TOOL_NAME, "notes/today.txt")
            self.assertEqual(registry.call(action), "hello  உலகம்\n")
            with self.assertRaises(PermissionDeniedError):
                registry.call(action, policy=ExecutionPolicy(max_attempts=3))
        self.assertEqual(requests, [ApprovalRequest(TOOL_NAME, "notes/today.txt")] * 2)

    def test_runtime_can_use_read_with_existing_sequential_planner(self):
        with restricted_file_tool(self.root, ("notes/today.txt",)) as tool:
            registry = ToolRegistry((tool,), approval=lambda request: request.text == "notes/today.txt")
            planner = SequentialPlanner("read note", (TOOL_NAME,), registry)
            result = run_agent("read note", "notes/today.txt", planner, registry, max_steps=2)
        self.assertIs(result.status, Status.COMPLETED)
        self.assertEqual(result.output, "hello  உலகம்\n")
        self.assertEqual(len(result.state.observations), 1)

    def test_offline_model_cannot_bypass_scope_or_approval(self):
        with restricted_file_tool(self.root, ("notes/today.txt",)) as tool:
            for path, approval, status in (
                ("notes/today.txt", None, Status.APPROVAL_REQUIRED),
                ("other.txt", lambda request: True, Status.PERMISSION_DENIED),
                ("../outside.txt", lambda request: True, Status.PERMISSION_DENIED),
                ("notes/today.txt", lambda request: True, Status.COMPLETED),
            ):
                with self.subTest(path=path, status=status):
                    registry = ToolRegistry((tool,), approval=approval)
                    adapter = ScriptedModel((
                        json.dumps({"type": "action", "tool": TOOL_NAME, "text": path}),
                        json.dumps({"type": "finish", "output": "done"}),
                    ))
                    result = run_agent("read note", "", ModelPlanner(adapter, registry), registry)
                    self.assertIs(result.status, status)
                    if status is Status.COMPLETED:
                        self.assertEqual(result.state.observations[0].output, "hello  உலகம்\n")
                    else:
                        self.assertEqual(result.state.observations, ())
                        self.assertIsNone(result.output)

    def test_unlisted_and_ambiguous_paths_denied_before_read(self):
        bad_paths = (
            "", "other.txt", "NOTES/today.txt", "notes/TODAY.txt", "../outside.txt",
            str(self.outside), "./notes/today.txt", "notes//today.txt", "notes/../notes/today.txt",
            "notes/today.txt/", "notes\\today.txt", "notes/today.txt\x00", ".env",
            "notes/today.txt\n", "%2e%2e/outside.txt",
        )
        with restricted_file_tool(self.root, ("notes/today.txt",)) as tool:
            registry = ToolRegistry((tool,), approval=lambda request: True)
            with patch("agent.file_tools._read") as reader:
                for path in bad_paths:
                    with self.subTest(path=path), self.assertRaises(PermissionDeniedError):
                        registry.call(Action(TOOL_NAME, path))
                reader.assert_not_called()

    def test_symlink_leaf_is_rejected_even_if_allowlisted(self):
        link = self.root / "link.txt"
        link.symlink_to(self.outside)
        with self.assertRaises(PermissionDeniedError):
            self.read("link.txt", paths=("link.txt",))

    def test_symlink_parent_and_internal_symlink_are_rejected(self):
        (self.root / "outside-dir").symlink_to(self.parent, target_is_directory=True)
        (self.root / "inside-dir").symlink_to(self.root / "notes", target_is_directory=True)
        for path in ("outside-dir/outside.txt", "inside-dir/today.txt"):
            with self.subTest(path=path), self.assertRaises(FileReadError):
                self.read(path, paths=(path,))

    def test_symlink_root_is_rejected(self):
        link = self.parent / "link-root"
        link.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(FileReadError):
            with restricted_file_tool(link, ("notes/today.txt",)):
                self.fail("Symlink root accepted")

    def test_hardlink_to_outside_is_rejected(self):
        os.link(self.outside, self.root / "link.txt")
        with self.assertRaises(PermissionDeniedError):
            self.read("link.txt", paths=("link.txt",))

    def test_directory_fifo_and_missing_file_are_not_read(self):
        (self.root / "dir").mkdir()
        os.mkfifo(self.root / "pipe")
        with patch("agent.file_tools.os.read") as read:
            for name in ("dir", "pipe"):
                with self.subTest(name=name), self.assertRaises(PermissionDeniedError):
                    self.read(name, paths=(name,))
            with self.assertRaises(FileReadError):
                self.read("missing.txt", paths=("missing.txt",))
            read.assert_not_called()

    def test_strict_byte_limit_and_utf8_decoding(self):
        self.note.write_bytes("é".encode())
        self.assertEqual(self.read(max_bytes=2), "é")
        with self.assertRaisesRegex(FileReadError, "byte limit"):
            self.read(max_bytes=1)
        self.note.write_bytes(b"\xff")
        with self.assertRaisesRegex(FileReadError, "UTF-8"):
            self.read()
        self.note.write_bytes(b"a" * 65537)
        with self.assertRaisesRegex(FileReadError, "byte limit"):
            self.read()

    def test_file_growth_during_read_is_bounded(self):
        self.note.write_bytes(b"abcd")
        real_read = os.read
        requests = []

        def grow(fd, size):
            requests.append(size)
            if len(requests) == 1:
                with self.note.open("ab") as f:
                    f.write(b"e" * 100)
            return real_read(fd, size)

        with patch("agent.file_tools.os.read", side_effect=grow):
            with self.assertRaisesRegex(FileReadError, "byte limit"):
                self.read(max_bytes=4)
        self.assertEqual(requests, [5])

    def test_same_size_change_during_read_is_rejected(self):
        self.note.write_bytes(b"abcd")
        initial = self.note.stat()
        real_read = os.read
        changed = False

        def change(fd, size):
            nonlocal changed
            if not changed:
                changed = True
                self.note.write_bytes(b"wxyz")
                os.utime(self.note, ns=(initial.st_atime_ns, initial.st_mtime_ns + 1_000_000_000))
            return real_read(fd, size)

        with patch("agent.file_tools.os.read", side_effect=change):
            with self.assertRaisesRegex(FileReadError, "changed"):
                self.read()

    def test_file_replacement_between_stat_and_open_is_rejected(self):
        replacement = self.root / "replacement.txt"
        replacement.write_text("replacement", encoding="utf-8")
        real_open = os.open

        def replace_leaf(path, flags, *args, **kwargs):
            if path == "today.txt":
                replacement.replace(self.note)
            return real_open(path, flags, *args, **kwargs)

        with restricted_file_tool(self.root, ("notes/today.txt",)) as tool:
            registry = ToolRegistry((tool,), approval=lambda request: True)
            with patch("agent.file_tools.os.open", side_effect=replace_leaf), patch("agent.file_tools.os.read") as read:
                with self.assertRaisesRegex(FileReadError, "changed"):
                    registry.call(Action(TOOL_NAME, "notes/today.txt"))
                read.assert_not_called()

    def test_root_descriptor_is_pinned_and_closed(self):
        with restricted_file_tool(self.root, ("notes/today.txt",)) as tool:
            registry = ToolRegistry((tool,), approval=lambda request: True)
            action = Action(TOOL_NAME, "notes/today.txt")
            self.root.rename(self.parent / "original-inputs")
            (self.root / "notes").mkdir(parents=True)
            (self.root / "notes" / "today.txt").write_text("replacement", encoding="utf-8")
            self.assertEqual(registry.call(action), "hello  உலகம்\n")
        with self.assertRaisesRegex(FileReadError, "closed"):
            registry.call(action)

    def test_runtime_sanitizes_failed_reads_and_does_not_retry(self):
        with restricted_file_tool(self.root, ("missing.txt",)) as tool:
            registry = ToolRegistry((tool,), approval=lambda request: True)
            planner = lambda state: Action(TOOL_NAME, "missing.txt") if not state.observations else Finish("done")
            with patch("agent.file_tools._read", side_effect=OSError("private path")) as read:
                result = run_agent("read note", "", planner, registry, policy=ExecutionPolicy(max_attempts=3))
                read.assert_called_once()
        self.assertIs(result.status, Status.FAILED)
        self.assertEqual(result.error, "Execution failed: FileReadError")
        self.assertEqual(result.state.observations, ())
        self.assertNotIn("private path", repr(result))

    def test_descriptors_closed_after_failed_read_and_context_exit(self):
        real_open = os.open
        opened_fds = []

        def record_open(*args, **kwargs):
            fd = real_open(*args, **kwargs)
            opened_fds.append(fd)
            return fd

        with patch("agent.file_tools.os.fstat", wraps=os.fstat) as stat_call:
            with restricted_file_tool(self.root, ("notes/today.txt",)) as tool:
                root_fd = stat_call.call_args.args[0]
                registry = ToolRegistry((tool,), approval=lambda request: True)
                with patch("agent.file_tools.os.open", side_effect=record_open), patch("agent.file_tools.os.read", side_effect=OSError):
                    with self.assertRaises(FileReadError):
                        registry.call(Action(TOOL_NAME, "notes/today.txt"))
                self.assertEqual(len(opened_fds), 2)
                for fd in opened_fds:
                    with self.assertRaises(OSError):
                        os.fstat(fd)
                self.assertTrue(os.fstat(root_fd))
            with self.assertRaises(OSError):
                os.fstat(root_fd)


if __name__ == "__main__":
    unittest.main()
