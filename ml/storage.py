"""Persistent SQLite email record logging and thread-history lookup for MailZen."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT / "data" / "mailzen_records.db"


def normalize_thread_subject(subject: str) -> str:
    """Strip Re:/Fwd:/Fw: prefixes to derive a canonical conversation subject key."""
    cleaned = re.sub(r"(?i)^(?:\s*(?:re|fwd?)\s*:\s*)+", "", subject or "").strip().lower()
    return cleaned or "(no subject)"


class EmailRecordStore:
    """Lightweight SQLite store logging inspected emails for auditability and thread lookup."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS email_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at_utc TEXT NOT NULL,
                    thread_key TEXT NOT NULL,
                    sender TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    body TEXT NOT NULL,
                    had_previous_context INTEGER NOT NULL,
                    previous_email_excerpt TEXT,
                    verdict TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    phishing_probability REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    context_indicators_json TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_email_records_thread_key ON email_records(thread_key, id DESC)"
            )

    def log_analysis(
        self,
        sender: str,
        subject: str,
        body: str,
        result: dict[str, Any],
        previous_email_text: str | None = None,
        thread_key: str | None = None,
    ) -> int:
        """Persist an inspection record and return its inserted row ID."""
        key = thread_key.strip() if thread_key and thread_key.strip() else normalize_thread_subject(subject)
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        indicators = result.get("context_indicators") or []
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO email_records (
                    created_at_utc, thread_key, sender, subject, body,
                    had_previous_context, previous_email_excerpt,
                    verdict, confidence, phishing_probability, latency_ms,
                    context_indicators_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    key,
                    sender or "unknown",
                    subject or "(no subject)",
                    body or "",
                    1 if (previous_email_text and previous_email_text.strip()) else 0,
                    (previous_email_text or "")[:500],
                    str(result["verdict"]),
                    float(result["confidence"]),
                    float(result["probabilities"]["phishing"]),
                    float(result.get("latency_ms", 0.0)),
                    json.dumps(indicators),
                ),
            )
            return int(cur.lastrowid)

    def get_latest_by_thread_key(self, subject_or_key: str) -> dict[str, Any] | None:
        """Fetch the most recent logged email matching a subject/thread key for future context."""
        key = normalize_thread_subject(subject_or_key)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM email_records WHERE thread_key = ? ORDER BY id DESC LIMIT 1",
                (key,),
            ).fetchone()
            return dict(row) if row else None

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent logged inspections ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM email_records ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
