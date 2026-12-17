"""Multi-turn conversation memory with sliding window and optional SQLite persistence."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

VALID_ROLES: frozenset[str] = frozenset({"user", "assistant", "system"})


class ConversationMemory:
    """Thread-safe multi-turn conversation history store.

    Stores messages per session in chronological order and retains at most
    ``max_turns * 2`` messages (representing ``max_turns`` user/assistant exchanges).
    Uses in-memory storage by default, or SQLite when ``db_path`` is provided.
    """

    def __init__(
        self,
        max_turns: int = 10,
        db_path: str | Path | None = None,
    ) -> None:
        if max_turns < 0:
            raise ValueError("max_turns must be >= 0")

        self.max_turns: int = max_turns
        self.db_path: str | None = str(db_path) if db_path is not None else None
        self._lock = threading.Lock()
        self._sessions: dict[str, list[dict[str, str]]] = {}
        self._conn: sqlite3.Connection | None = None

        if self.db_path is not None:
            self._init_db(self.db_path)

    @property
    def _max_messages(self) -> int:
        return self.max_turns * 2

    def _init_db(self, db_path: str) -> None:
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversation_messages_session_id
                    ON conversation_messages (session_id, id)
                """
            )

    def add_message(self, session_id: str, role: str, content: str) -> None:
        """Append a message to a session and trim to the sliding window."""
        if not session_id:
            raise ValueError("session_id must be a non-empty string")
        if role not in VALID_ROLES:
            valid = ", ".join(sorted(VALID_ROLES))
            raise ValueError(f"Invalid role {role!r}. Must be one of: {valid}")

        with self._lock:
            limit = self._max_messages
            if self._conn is not None:
                with self._conn:
                    if limit == 0:
                        self._conn.execute(
                            "DELETE FROM conversation_messages WHERE session_id = ?",
                            (session_id,),
                        )
                        return
                    self._conn.execute(
                        "INSERT INTO conversation_messages (session_id, role, content) "
                        "VALUES (?, ?, ?)",
                        (session_id, role, content),
                    )
                    self._conn.execute(
                        """
                        DELETE FROM conversation_messages
                        WHERE session_id = ?
                          AND id NOT IN (
                              SELECT id FROM conversation_messages
                              WHERE session_id = ?
                              ORDER BY id DESC
                              LIMIT ?
                          )
                        """,
                        (session_id, session_id, limit),
                    )
            else:
                if limit == 0:
                    self._sessions.pop(session_id, None)
                    return
                history = self._sessions.setdefault(session_id, [])
                history.append({"role": role, "content": content})
                if len(history) > limit:
                    del history[:-limit]

    def _get_history_unlocked(self, session_id: str) -> list[dict[str, str]]:
        limit = self._max_messages
        if limit == 0:
            return []

        if self._conn is not None:
            cursor = self._conn.execute(
                """
                SELECT role, content
                FROM (
                    SELECT id, role, content
                    FROM conversation_messages
                    WHERE session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                )
                ORDER BY id ASC
                """,
                (session_id, limit),
            )
            return [{"role": row[0], "content": row[1]} for row in cursor.fetchall()]

        history = self._sessions.get(session_id, [])
        trimmed = history[-limit:]
        return [{"role": msg["role"], "content": msg["content"]} for msg in trimmed]

    def get_history(self, session_id: str) -> list[dict[str, str]]:
        """Return retained messages for ``session_id`` in chronological order."""
        with self._lock:
            return self._get_history_unlocked(session_id)

    def clear(self, session_id: str) -> None:
        """Delete all stored messages for ``session_id``."""
        with self._lock:
            if self._conn is not None:
                with self._conn:
                    self._conn.execute(
                        "DELETE FROM conversation_messages WHERE session_id = ?",
                        (session_id,),
                    )
            else:
                self._sessions.pop(session_id, None)

    def turn_count(self, session_id: str) -> int:
        """Return the number of user messages currently retained for ``session_id``."""
        with self._lock:
            history = self._get_history_unlocked(session_id)
            return sum(1 for msg in history if msg["role"] == "user")

    def list_sessions(self) -> list[str]:
        """Return sorted list of session IDs with retained messages."""
        with self._lock:
            if self._conn is not None:
                cursor = self._conn.execute(
                    "SELECT DISTINCT session_id FROM conversation_messages "
                    "ORDER BY session_id ASC"
                )
                return [row[0] for row in cursor.fetchall()]
            return sorted(
                sid for sid, msgs in self._sessions.items() if msgs
            )

    def close(self) -> None:
        """Close the underlying SQLite connection, if any."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> ConversationMemory:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()
