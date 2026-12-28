"""Opt-in SQLite session memory with scoped capacity and expiration."""
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from time import time
from typing import Callable, Iterator

from agent.memory import MAX_ENTRIES, MemoryEntry, MemorySnapshot, _validate_key


class MemoryStorageError(RuntimeError):
    """Persistent memory could not be accessed; details are not exposed."""


class SQLiteMemoryStore:
    """Host-owned local database; each instance accesses one explicit scope.

    No automatic capture or model write access. Database files are plaintext.
    """

    def __init__(
        self, path: str | Path, scope: str, *, capacity: int = 32,
        retention_seconds: int = 86400, clock: Callable[[], float] = time,
    ):
        if type(scope) is not str or not scope.strip() or len(scope) > 64:
            raise ValueError("Memory scope must be a nonempty string of at most 64 characters")
        if type(capacity) is not int or not 1 <= capacity <= MAX_ENTRIES:
            raise ValueError("Memory capacity must be an integer from 1 to 128")
        if type(retention_seconds) is not int or not 1 <= retention_seconds <= 30 * 86400:
            raise ValueError("Retention must be an integer of 1 second to 30 days")
        if not callable(clock):
            raise TypeError("Memory clock must be callable")
        if not isinstance(path, (str, Path)) or not str(path).strip() or str(path) == ":memory:":
            raise ValueError("An explicit local database path is required")

        self._path = Path(path).absolute()
        self._scope = scope
        self._capacity = capacity
        self._retention = retention_seconds
        self._clock = clock
        with self._transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS agent_memory (
                write_id INTEGER PRIMARY KEY AUTOINCREMENT,
                scope TEXT NOT NULL,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                expires_at REAL NOT NULL,
                UNIQUE(scope, key)
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS agent_memory_scope_order ON agent_memory(scope, write_id)")

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """Serialize scoped mutation, eviction and snapshot cleanup atomically."""
        try:
            with closing(sqlite3.connect(self._path, timeout=2.0)) as db:
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    yield db
        except sqlite3.Error:
            raise MemoryStorageError("Persistent memory operation failed") from None

    def _now(self) -> float:
        now = self._clock()
        if type(now) not in (int, float) or not 0 <= now <= 10**12:
            raise ValueError("Memory clock must return a finite nonnegative epoch time")
        return float(now)

    def _expire(self, db: sqlite3.Connection, now: float) -> int:
        return db.execute(
            "DELETE FROM agent_memory WHERE scope = ? AND expires_at <= ?",
            (self._scope, now),
        ).rowcount

    def _trim(self, db: sqlite3.Connection) -> None:
        db.execute(
            """DELETE FROM agent_memory WHERE scope = ? AND write_id NOT IN (
                SELECT write_id FROM agent_memory WHERE scope = ?
                ORDER BY write_id DESC LIMIT ?
            )""",
            (self._scope, self._scope, self._capacity),
        )

    def put(self, key: str, value: str) -> None:
        entry = MemoryEntry(key, value)
        with self._transaction() as db:
            now = self._now()
            self._expire(db, now)
            db.execute("DELETE FROM agent_memory WHERE scope = ? AND key = ?", (self._scope, entry.key))
            db.execute(
                "INSERT INTO agent_memory(scope, key, value, expires_at) VALUES (?, ?, ?, ?)",
                (self._scope, entry.key, entry.value, now + self._retention),
            )
            self._trim(db)

    def delete(self, key: str) -> bool:
        _validate_key(key)
        with self._transaction() as db:
            self._expire(db, self._now())
            return db.execute(
                "DELETE FROM agent_memory WHERE scope = ? AND key = ?",
                (self._scope, key),
            ).rowcount == 1

    def clear(self) -> None:
        with self._transaction() as db:
            db.execute("DELETE FROM agent_memory WHERE scope = ?", (self._scope,))

    def purge_expired(self) -> int:
        """Remove expired records in this scope; return the number deleted."""
        with self._transaction() as db:
            return self._expire(db, self._now())

    def snapshot(self) -> MemorySnapshot:
        with self._transaction() as db:
            self._expire(db, self._now())
            self._trim(db)
            rows = db.execute(
                "SELECT key, value FROM agent_memory WHERE scope = ? ORDER BY write_id",
                (self._scope,),
            ).fetchall()
            return MemorySnapshot(tuple(MemoryEntry(key, value) for key, value in rows))
