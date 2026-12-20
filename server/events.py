"""SQLite event log with snapshots, so safety incidents can be reviewed later."""

from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SNAP_DIR = DATA_DIR / "snapshots"


class EventLog:
    def __init__(self, path: Path = DATA_DIR / "events.db", max_rows: int = 2000):
        SNAP_DIR.mkdir(parents=True, exist_ok=True)
        self.max_rows = max_rows
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL, session TEXT, mode TEXT, level TEXT,
                kind TEXT, message TEXT, snapshot TEXT)"""
        )
        self._db.commit()

    def add(self, session: str, mode: str, level: str, kind: str, message: str, frame: np.ndarray | None) -> None:
        snap = None
        if frame is not None:
            snap = f"{int(time.time())}_{uuid.uuid4().hex[:8]}.jpg"
            cv2.imwrite(str(SNAP_DIR / snap), frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with self._lock:
            self._db.execute(
                "INSERT INTO events (ts, session, mode, level, kind, message, snapshot) VALUES (?,?,?,?,?,?,?)",
                (time.time(), session, mode, level, kind, message, snap),
            )
            self._trim()
            self._db.commit()

    def _trim(self) -> None:
        rows = self._db.execute(
            "SELECT snapshot FROM events WHERE id <= (SELECT MAX(id) FROM events) - ?", (self.max_rows,)
        ).fetchall()
        for (snap,) in rows:
            if snap:
                (SNAP_DIR / snap).unlink(missing_ok=True)
        self._db.execute("DELETE FROM events WHERE id <= (SELECT MAX(id) FROM events) - ?", (self.max_rows,))

    def recent(self, session: str | None = None, limit: int = 100) -> list[dict]:
        q = "SELECT id, ts, session, mode, level, kind, message, snapshot FROM events"
        args: tuple = ()
        if session:
            q += " WHERE session = ?"
            args = (session,)
        q += " ORDER BY id DESC LIMIT ?"
        with self._lock:
            rows = self._db.execute(q, (*args, limit)).fetchall()
        keys = ["id", "ts", "session", "mode", "level", "kind", "message", "snapshot"]
        return [dict(zip(keys, r)) for r in rows]
