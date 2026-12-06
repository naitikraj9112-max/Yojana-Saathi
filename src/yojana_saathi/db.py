"""SQLite + FTS5 persistence for scheme catalog, user sessions, and conversation history."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from .models import CitizenProfile, Scheme, UserSession


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class YojanaDatabase:
    """Thread-safe SQLite store with FTS5 indexing for scheme knowledge and user sessions."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schemes (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    short_name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    level TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    search_text TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS schemes_fts USING fts5(
                    id UNINDEXED,
                    name,
                    short_name,
                    category,
                    search_text,
                    tokenize = 'unicode61'
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_sessions (
                    chat_id TEXT PRIMARY KEY,
                    language_code TEXT NOT NULL DEFAULT 'unknown',
                    language_locked INTEGER NOT NULL DEFAULT 0,
                    profile_json TEXT NOT NULL DEFAULT '{}',
                    last_matched_ids TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL
                )
                """
            )
            # Lightweight migration for older DBs missing language_locked
            cols = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(user_sessions)").fetchall()
            }
            if "language_locked" not in cols:
                self._conn.execute(
                    "ALTER TABLE user_sessions ADD COLUMN language_locked INTEGER NOT NULL DEFAULT 0"
                )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    detected_language TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_turns_chat_id
                ON conversation_turns(chat_id, id DESC)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS interaction_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL,
                    input_type TEXT NOT NULL,
                    detected_language TEXT,
                    matched_scheme_ids TEXT NOT NULL,
                    latency_ms INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def seed_schemes_from_file(self, schemes_path: str | Path) -> int:
        """Load curated schemes JSON into SQLite and rebuild the FTS5 index."""
        raw = json.loads(Path(schemes_path).read_text(encoding="utf-8"))
        schemes = [Scheme.model_validate(item) for item in raw]
        return self.upsert_schemes(schemes)

    def upsert_schemes(self, schemes: list[Scheme]) -> int:
        """Replace scheme records and rebuild FTS5 index atomically."""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM schemes")
            self._conn.execute("DELETE FROM schemes_fts")
            for scheme in schemes:
                search_text = " ".join(
                    [
                        scheme.name,
                        scheme.short_name,
                        scheme.ministry,
                        scheme.category,
                        " ".join(scheme.states),
                        scheme.benefit_summary,
                        scheme.eligibility_summary,
                        " ".join(scheme.keywords),
                        " ".join(scheme.required_documents),
                    ]
                )
                payload = scheme.model_dump_json()
                self._conn.execute(
                    """
                    INSERT INTO schemes (id, name, short_name, category, level, payload_json, search_text)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        scheme.id,
                        scheme.name,
                        scheme.short_name,
                        scheme.category,
                        scheme.level,
                        payload,
                        search_text,
                    ),
                )
                self._conn.execute(
                    """
                    INSERT INTO schemes_fts (id, name, short_name, category, search_text)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        scheme.id,
                        scheme.name,
                        scheme.short_name,
                        scheme.category,
                        search_text,
                    ),
                )
        return len(schemes)

    def list_schemes(self) -> list[Scheme]:
        """Return all schemes stored in the database."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM schemes ORDER BY rowid ASC"
            ).fetchall()
        return [Scheme.model_validate_json(row["payload_json"]) for row in rows]

    def get_scheme(self, scheme_id: str) -> Scheme | None:
        """Fetch a single scheme by ID."""
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM schemes WHERE id = ?", (scheme_id,)
            ).fetchone()
        if not row:
            return None
        return Scheme.model_validate_json(row["payload_json"])

    def search_schemes_fts(self, tokens: list[str], limit: int = 10) -> list[tuple[str, float]]:
        """Query FTS5 index using OR-joined sanitized tokens; returns (scheme_id, rank_score)."""
        clean_tokens = [
            "".join(ch for ch in tok.lower() if ch.isalnum() or ch == "_")
            for tok in tokens
        ]
        clean_tokens = [t for t in clean_tokens if len(t) >= 2]
        if not clean_tokens:
            return []

        match_expr = " OR ".join(f"{tok}*" for tok in dict.fromkeys(clean_tokens))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, -bm25(schemes_fts) AS relevance
                FROM schemes_fts
                WHERE schemes_fts MATCH ?
                ORDER BY bm25(schemes_fts) ASC
                LIMIT ?
                """,
                (match_expr, limit),
            ).fetchall()
        return [(row["id"], float(row["relevance"])) for row in rows]

    def get_or_create_session(self, chat_id: str) -> UserSession:
        """Fetch existing user session or create a blank one."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM user_sessions WHERE chat_id = ?", (str(chat_id),)
            ).fetchone()
            if row:
                return UserSession(
                    chat_id=row["chat_id"],
                    language_code=row["language_code"],
                    language_locked=bool(row["language_locked"]),
                    profile=CitizenProfile.model_validate_json(row["profile_json"]),
                    last_matched_ids=json.loads(row["last_matched_ids"]),
                    updated_at=row["updated_at"],
                )
            now = _utc_now()
            session = UserSession(chat_id=str(chat_id), updated_at=now)
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO user_sessions (chat_id, language_code, language_locked, profile_json, last_matched_ids, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session.chat_id,
                        session.language_code,
                        int(session.language_locked),
                        session.profile.model_dump_json(),
                        "[]",
                        now,
                    ),
                )
            return session

    def save_session(self, session: UserSession) -> None:
        """Persist updated user session state."""
        now = _utc_now()
        session.updated_at = now
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO user_sessions (chat_id, language_code, language_locked, profile_json, last_matched_ids, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(chat_id) DO UPDATE SET
                    language_code = excluded.language_code,
                    language_locked = excluded.language_locked,
                    profile_json = excluded.profile_json,
                    last_matched_ids = excluded.last_matched_ids,
                    updated_at = excluded.updated_at
                """,
                (
                    session.chat_id,
                    session.language_code,
                    int(session.language_locked),
                    session.profile.model_dump_json(),
                    json.dumps(session.last_matched_ids),
                    now,
                ),
            )

    def reset_session(self, chat_id: str, keep_language: bool = True) -> UserSession:
        """Clear citizen profile and history (important for shared phones)."""
        existing = self.get_or_create_session(chat_id)
        lang = existing.language_code if keep_language else "unknown"
        locked = existing.language_locked if keep_language else False
        fresh = UserSession(
            chat_id=str(chat_id),
            language_code=lang,
            language_locked=locked,
            updated_at=_utc_now(),
        )
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM conversation_turns WHERE chat_id = ?", (str(chat_id),)
            )
        self.save_session(fresh)
        return fresh

    def append_turn(
        self,
        chat_id: str,
        role: str,
        content: str,
        detected_language: str | None = None,
    ) -> None:
        """Record a user or assistant conversation turn."""
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO conversation_turns (chat_id, role, content, detected_language, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (str(chat_id), role, content, detected_language, _utc_now()),
            )

    def get_recent_turns(self, chat_id: str, limit: int = 8) -> list[dict[str, str]]:
        """Return recent conversation turns in chronological order."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT role, content
                FROM conversation_turns
                WHERE chat_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (str(chat_id), limit),
            ).fetchall()
        return [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]

    def log_interaction(
        self,
        chat_id: str,
        input_type: str,
        detected_language: str | None,
        matched_scheme_ids: list[str],
        latency_ms: int,
    ) -> None:
        """Record telemetry for analytics and debugging."""
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO interaction_logs (
                    chat_id, input_type, detected_language, matched_scheme_ids, latency_ms, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    str(chat_id),
                    input_type,
                    detected_language,
                    json.dumps(matched_scheme_ids),
                    latency_ms,
                    _utc_now(),
                ),
            )
