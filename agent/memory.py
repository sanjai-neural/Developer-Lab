"""Bounded, host-controlled, volatile memory for agent sessions."""
from dataclasses import dataclass, field
from typing import Protocol


MAX_ENTRIES = 128
MAX_KEY_LENGTH = 64
MAX_VALUE_LENGTH = 4096


def _validate_key(key: str) -> None:
    if type(key) is not str or not key.strip() or len(key) > MAX_KEY_LENGTH:
        raise ValueError("Memory key must be a nonempty string of at most 64 characters")


@dataclass(frozen=True)
class MemoryEntry:
    key: str = field(repr=False)
    value: str = field(repr=False)

    def __post_init__(self) -> None:
        _validate_key(self.key)
        if type(self.value) is not str or len(self.value) > MAX_VALUE_LENGTH:
            raise ValueError("Memory value must be a string of at most 4096 characters")


@dataclass(frozen=True)
class MemorySnapshot:
    """Immutable, size-limited copy of host-selected session context."""

    entries: tuple[MemoryEntry, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        if type(self.entries) is not tuple or len(self.entries) > MAX_ENTRIES:
            raise ValueError("Memory snapshot must be a tuple of at most 128 entries")
        keys: set[str] = set()
        for entry in self.entries:
            if type(entry) is not MemoryEntry or entry.key in keys:
                raise ValueError("Invalid or duplicate memory entry")
            keys.add(entry.key)

    def get(self, key: str) -> str | None:
        _validate_key(key)
        return next((entry.value for entry in self.entries if entry.key == key), None)


class MemoryStore(Protocol):
    """Host-owned session store; the runtime consumes snapshots, not write access."""

    def put(self, key: str, value: str) -> None: ...
    def delete(self, key: str) -> bool: ...
    def clear(self) -> None: ...
    def snapshot(self) -> MemorySnapshot: ...


class InMemoryStore:
    """One volatile store per trusted session, evicting the oldest write.

    Reads do not change eviction order. No file, network, global state or
    automatic capture is involved. Callers must synchronize concurrent use.
    """

    def __init__(self, capacity: int = 32):
        if type(capacity) is not int or not 1 <= capacity <= MAX_ENTRIES:
            raise ValueError("Memory capacity must be an integer from 1 to 128")
        self._capacity = capacity
        self._entries: dict[str, MemoryEntry] = {}

    def put(self, key: str, value: str) -> None:
        entry = MemoryEntry(key, value)
        # Validate before mutation; an update refreshes the write order.
        self._entries.pop(key, None)
        self._entries[key] = entry
        if len(self._entries) > self._capacity:
            del self._entries[next(iter(self._entries))]

    def delete(self, key: str) -> bool:
        _validate_key(key)
        return self._entries.pop(key, None) is not None

    def clear(self) -> None:
        self._entries.clear()

    def snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(tuple(self._entries.values()))
