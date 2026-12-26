import unittest
from dataclasses import FrozenInstanceError

from agent.memory import InMemoryStore, MemoryEntry, MemorySnapshot


class MemoryTests(unittest.TestCase):
    def test_put_update_delete_and_clear(self):
        store = InMemoryStore()
        self.assertIsNone(store.snapshot().get("style"))
        store.put("style", "brief")
        store.put("style", "detailed")
        self.assertEqual(store.snapshot().get("style"), "detailed")
        self.assertTrue(store.delete("style"))
        self.assertFalse(store.delete("style"))
        store.put("empty", "")
        self.assertEqual(store.snapshot().get("empty"), "")
        store.clear()
        self.assertEqual(store.snapshot(), MemorySnapshot())

    def test_oldest_write_eviction_and_update_refresh(self):
        store = InMemoryStore(capacity=2)
        store.put("a", "1")
        store.put("b", "2")
        store.put("a", "3")
        self.assertEqual(store.snapshot().get("b"), "2")
        store.put("c", "4")
        self.assertEqual(store.snapshot().entries, (MemoryEntry("a", "3"), MemoryEntry("c", "4")))

    def test_reads_do_not_refresh_eviction(self):
        store = InMemoryStore(capacity=2)
        store.put("a", "1")
        store.put("b", "2")
        self.assertEqual(store.snapshot().get("a"), "1")
        store.put("c", "3")
        self.assertIsNone(store.snapshot().get("a"))

    def test_snapshots_are_immutable_and_independent(self):
        store = InMemoryStore()
        store.put("a", "original")
        snapshot = store.snapshot()
        store.put("a", "updated")
        store.clear()
        self.assertEqual(snapshot.get("a"), "original")
        self.assertEqual(store.snapshot(), MemorySnapshot())
        with self.assertRaises(FrozenInstanceError):
            snapshot.entries = ()
        with self.assertRaises(FrozenInstanceError):
            snapshot.entries[0].value = "changed"

    def test_store_instances_do_not_share_memory(self):
        first, second = InMemoryStore(), InMemoryStore()
        first.put("scope", "one")
        second.put("scope", "two")
        self.assertEqual(first.snapshot().get("scope"), "one")
        self.assertEqual(second.snapshot().get("scope"), "two")

    def test_invalid_writes_are_atomic(self):
        store = InMemoryStore(capacity=1)
        store.put("a", "keep")
        for key, value in (("", "x"), (" ", "x"), ("x" * 65, "x"), ("b", "x" * 4097),
                           (None, "x"), ("b", None), ("b", 1)):
            with self.subTest(key=key, value_type=type(value).__name__), self.assertRaises(ValueError):
                store.put(key, value)
        self.assertEqual(store.snapshot().entries, (MemoryEntry("a", "keep"),))

    def test_exact_entry_size_limits(self):
        store = InMemoryStore()
        store.put("x" * 64, "δ" * 4096)
        self.assertEqual(store.snapshot().get("x" * 64), "δ" * 4096)

    def test_invalid_capacity_and_snapshot_shape(self):
        for capacity in (0, 129, True, 1.5, None):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                InMemoryStore(capacity)
        for entries in ([MemoryEntry("a", "x")], (None,),
                        (MemoryEntry("a", "x"), MemoryEntry("a", "y")),
                        tuple(MemoryEntry(str(i), "") for i in range(129))):
            with self.subTest(entries_type=type(entries).__name__), self.assertRaises(ValueError):
                MemorySnapshot(entries)

    def test_invalid_lookup_and_delete(self):
        store = InMemoryStore()
        for key in (None, "", " "):
            with self.subTest(key=key), self.assertRaises(ValueError):
                store.delete(key)
            with self.assertRaises(ValueError):
                store.snapshot().get(key)

    def test_repr_does_not_display_key_or_value(self):
        entry = MemoryEntry("private key", "private value")
        snapshot = MemorySnapshot((entry,))
        for value in (repr(entry), repr(snapshot)):
            self.assertNotIn("private", value)
