import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from contextlib import closing

from agent.core import Finish, Status, run_agent
from agent.memory import MemoryEntry, MemorySnapshot
from agent.models import ModelPlanner
from agent.persistent_memory import MemoryStorageError, SQLiteMemoryStore
from agent.planner import local_registry


class PersistentMemoryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "memory.sqlite3"
        self.now = 100.0

    def store(self, scope="session", **options):
        return SQLiteMemoryStore(self.path, scope, clock=lambda: self.now, **options)

    def test_persists_across_reopened_instances(self):
        first = self.store()
        first.put("style", "brief")
        second = self.store()
        self.assertEqual(second.snapshot().get("style"), "brief")
        second.put("style", "detailed")
        self.assertEqual(first.snapshot().get("style"), "detailed")

    def test_scopes_are_isolated_even_for_same_key(self):
        first, second = self.store("first"), self.store("second")
        first.put("style", "one")
        second.put("style", "two")
        self.assertEqual(first.snapshot().get("style"), "one")
        self.assertEqual(second.snapshot().get("style"), "two")
        self.assertTrue(first.delete("style"))
        self.assertFalse(first.delete("style"))
        first.put("format", "text")
        first.clear()
        self.assertEqual(first.snapshot(), MemorySnapshot())
        self.assertEqual(second.snapshot().get("style"), "two")

    def test_scope_and_key_are_parameterized(self):
        store = self.store("scope'; DROP TABLE agent_memory; --")
        store.put("key' OR 1=1 --", "literal; value")
        self.assertEqual(store.snapshot().get("key' OR 1=1 --"), "literal; value")
        self.assertEqual(self.store("other").snapshot(), MemorySnapshot())

    def test_capacity_evicts_oldest_write_and_update_refreshes_order(self):
        store = self.store(capacity=2)
        store.put("a", "1")
        store.put("b", "2")
        store.put("a", "3")
        store.put("c", "4")
        self.assertEqual(store.snapshot().entries, (MemoryEntry("a", "3"), MemoryEntry("c", "4")))

    def test_lower_capacity_reopen_trims_only_its_scope(self):
        large, other = self.store("a", capacity=3), self.store("b", capacity=3)
        for key in ("x", "y", "z"):
            large.put(key, key)
            other.put(key, key)
        small = self.store("a", capacity=1)
        self.assertEqual(small.snapshot().entries, (MemoryEntry("z", "z"),))
        self.assertEqual(len(large.snapshot().entries), 1)
        self.assertEqual(len(other.snapshot().entries), 3)

    def test_expiry_boundary_is_persisted_across_reopen(self):
        first = self.store(retention_seconds=10)
        first.put("a", "old")
        self.now = 109.9
        second = self.store(retention_seconds=100)
        self.assertEqual(second.snapshot().get("a"), "old")
        self.now = 110
        self.assertIsNone(second.snapshot().get("a"))

    def test_expiration_updates_only_when_record_is_rewritten(self):
        store = self.store(retention_seconds=10)
        store.put("a", "1")
        self.now = 105
        store.put("a", "2")
        self.now = 110
        self.assertEqual(store.snapshot().get("a"), "2")
        self.now = 115
        self.assertIsNone(store.snapshot().get("a"))

    def test_purge_expired_is_scope_specific(self):
        first, second = self.store("a", retention_seconds=1), self.store("b", retention_seconds=1)
        first.put("x", "a")
        second.put("x", "b")
        self.now = 101
        self.assertEqual(first.purge_expired(), 1)
        self.assertEqual(first.purge_expired(), 0)
        self.assertEqual(second.purge_expired(), 1)

    def test_snapshot_cleanup_removes_expired_rows_from_table(self):
        store = self.store(retention_seconds=1)
        store.put("a", "x")
        self.now = 101
        self.assertEqual(store.snapshot(), MemorySnapshot())
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM agent_memory").fetchone()[0], 0)

    def test_invalid_write_does_not_change_or_evict_records(self):
        store = self.store(capacity=1)
        store.put("a", "keep")
        for key, value in (("b", "x" * 4097), ("", "x"), ("b", None)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                store.put(key, value)
        self.assertEqual(store.snapshot().entries, (MemoryEntry("a", "keep"),))

    def test_invalid_configuration_does_not_create_db(self):
        for scope, options in (("", {}), ("a" * 65, {}), ("a", {"capacity": 0}),
                               ("a", {"retention_seconds": 0}), ("a", {"retention_seconds": 2592001}),
                               ("a", {"retention_seconds": True})):
            with self.subTest(scope=scope, options=options), self.assertRaises(ValueError):
                self.store(scope, **options)
        self.assertFalse(self.path.exists())

    def test_invalid_clock_fails_without_mutation(self):
        store = self.store()
        store.put("x", "keep")
        self.now = float("nan")
        with self.assertRaises(ValueError):
            store.put("x", "new")
        self.now = 100
        self.assertEqual(store.snapshot().get("x"), "keep")

    def test_database_failure_is_sanitized(self):
        invalid_path = Path(self.directory.name) / "missing-directory" / "private.sqlite3"
        with self.assertRaises(MemoryStorageError) as caught:
            SQLiteMemoryStore(invalid_path, "scope")
        self.assertEqual(str(caught.exception), "Persistent memory operation failed")

    def test_runtime_consumes_reopened_snapshot_only_when_explicit(self):
        self.store().put("style", "brief")
        snapshot = self.store().snapshot()
        def planner(state):
            return Finish(state.memory.get("style") or "default")
        result = run_agent("test", "", planner, local_registry(), memory=snapshot)
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(result.output, "brief")
        self.assertEqual(run_agent("test", "", planner, local_registry()).output, "default")

    def test_model_receives_no_write_handle(self):
        store = self.store()
        store.put("style", "brief")
        class Model:
            def respond(self, request):
                return '{"type":"remember","key":"style","value":"changed"}'
        registry = local_registry()
        result = run_agent("test", "", ModelPlanner(Model(), registry), registry, memory=store.snapshot())
        self.assertEqual(result.status, Status.FAILED)
        self.assertEqual(store.snapshot().get("style"), "brief")

    def test_prior_snapshot_survives_storage_deletion(self):
        store = self.store()
        store.put("style", "brief")
        snapshot = store.snapshot()
        store.clear()
        self.assertEqual(store.snapshot(), MemorySnapshot())
        self.assertEqual(snapshot.get("style"), "brief")

    def test_process_restart_preserves_record(self):
        code = (
            "import sys; from agent.persistent_memory import SQLiteMemoryStore; "
            "SQLiteMemoryStore(sys.argv[1], 'session', clock=lambda: 100.0).put('style', 'brief')"
        )
        completed = subprocess.run([sys.executable, "-c", code, str(self.path)],
                                   capture_output=True, text=True, timeout=10)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(self.store().snapshot().get("style"), "brief")

    def test_transaction_rolls_back_if_eviction_fails(self):
        store = self.store(capacity=1)
        store.put("a", "keep")
        with patch.object(store, "_trim", side_effect=sqlite3.OperationalError("private failure")):
            with self.assertRaises(MemoryStorageError):
                store.put("b", "new")
        self.assertEqual(store.snapshot().entries, (MemoryEntry("a", "keep"),))
