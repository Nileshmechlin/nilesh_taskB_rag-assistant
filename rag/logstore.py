"""SQLite log of every query (live and evaluation runs) and every ingestion attempt."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from .config import settings
from .models import Answer, IngestResult

_SCHEMA = """
CREATE TABLE IF NOT EXISTS queries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    query TEXT NOT NULL,
    status TEXT NOT NULL,
    answer TEXT,
    relevance REAL,
    groundedness REAL,
    citation_validity REAL,
    accuracy REAL,            -- only known for evaluation questions (ground truth available)
    latency_ms REAL,
    run_id TEXT,              -- NULL for live queries, eval run id otherwise
    category TEXT,            -- eval category (answerable / unanswerable / ...)
    payload TEXT              -- full Answer JSON
);
CREATE TABLE IF NOT EXISTS ingestions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    source TEXT, status TEXT, message TEXT, pages INTEGER, chunks INTEGER
);
"""


class LogStore:
    def __init__(self, path: Path | None = None):
        self.path = Path(path or settings.db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def _conn(self):
        return sqlite3.connect(self.path, timeout=10)

    def log_query(self, ans: Answer, *, accuracy: float | None = None, run_id: str | None = None,
                  category: str | None = None) -> int:
        grounded = ans.groundedness if ans.status == "answered" else None
        with self._lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO queries (ts, query, status, answer, relevance, groundedness, citation_validity, "
                "accuracy, latency_ms, run_id, category, payload) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (time.time(), ans.query, ans.status, ans.answer, ans.relevance, grounded,
                 ans.citation_validity if ans.status == "answered" else None, accuracy, ans.latency_ms, run_id,
                 category, ans.model_dump_json()))
            return int(cur.lastrowid)

    def log_ingest(self, r: IngestResult) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO ingestions (ts, source, status, message, pages, chunks) VALUES (?,?,?,?,?,?)",
                      (time.time(), r.source, r.status, r.message, r.pages, r.chunks))

    def recent_queries(self, limit: int = 200) -> list[dict]:
        with self._conn() as c:
            c.row_factory = sqlite3.Row
            rows = c.execute("SELECT id, ts, query, status, answer, relevance, groundedness, citation_validity, "
                             "accuracy, latency_ms, run_id, category FROM queries ORDER BY id DESC LIMIT ?",
                             (limit,)).fetchall()
            return [dict(r) for r in rows]

    def get_payload(self, qid: int) -> dict | None:
        with self._conn() as c:
            row = c.execute("SELECT payload FROM queries WHERE id=?", (qid,)).fetchone()
            return json.loads(row[0]) if row and row[0] else None

    def recent_ingestions(self, limit: int = 100) -> list[dict]:
        with self._conn() as c:
            c.row_factory = sqlite3.Row
            return [dict(r) for r in c.execute(
                "SELECT ts, source, status, message, pages, chunks FROM ingestions ORDER BY id DESC LIMIT ?",
                (limit,)).fetchall()]

    def clear_queries(self) -> None:
        with self._lock, self._conn() as c:
            c.execute("DELETE FROM queries")
