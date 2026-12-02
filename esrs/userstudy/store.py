"""SQLite storage for participant responses (schema version 2).

Tables
    participants  one row per participant; demographics written at the end
    impressions   one row per (participant, task, item) shown; was_green uses TAU
    clicks        one row per (participant, task, item) clicked; only shown items
    responses     one row per (participant, item_key): Likert answers at item level

Construct scores (PI, Trust, Transparency) are NOT stored; analysis.py derives
them as the mean of their item-level answers. CTR is likewise derived from
impressions and clicks, not stored.
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time
import uuid

from ..config import TAU

SCHEMA_VERSION = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS participants (
    pid                     TEXT PRIMARY KEY,
    condition               TEXT NOT NULL,
    started_at              REAL NOT NULL,
    finished_at             REAL,
    age                     INTEGER,
    gender                  TEXT,
    country                 TEXT,
    shopping_freq           TEXT,
    sustainability_attitude INTEGER,
    device                  TEXT,
    prior_exposure          TEXT
);
CREATE TABLE IF NOT EXISTS impressions (
    pid              TEXT NOT NULL,
    task_id          TEXT NOT NULL,
    item_id          TEXT NOT NULL,
    position         INTEGER,
    eco_score        REAL,
    was_green        INTEGER NOT NULL,   -- 1 if eco_score > TAU
    explanation_type TEXT NOT NULL,      -- 'none' (A, B) or e.g. 'environmental' (C)
    PRIMARY KEY (pid, task_id, item_id)
);
CREATE TABLE IF NOT EXISTS clicks (
    pid        TEXT NOT NULL,
    task_id    TEXT NOT NULL,
    item_id    TEXT NOT NULL,
    clicked_at REAL,
    PRIMARY KEY (pid, task_id, item_id)
);
CREATE TABLE IF NOT EXISTS responses (
    pid      TEXT NOT NULL,
    item_key TEXT NOT NULL,              -- PI1..PI3, T1..T3, Tr1..Tr3, Pe, Sp, Co, Fi
    value    INTEGER NOT NULL CHECK (value BETWEEN 1 AND 5),
    PRIMARY KEY (pid, item_key)
);
"""


class Store:
    def __init__(self, path="esrs_userstudy.sqlite"):
        self.path = path
        self._lock = threading.RLock()
        existed = os.path.exists(path)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self._init_schema()
        if not existed:
            print(f"[store] created {path}")

    def _init_schema(self):
        with self._lock:
            version = self.conn.execute("PRAGMA user_version").fetchone()[0]
            tables = {r[0] for r in self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            if version == 0 and not tables:
                self.conn.executescript(SCHEMA)
                self.conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                self.conn.commit()
            elif version != SCHEMA_VERSION:
                raise RuntimeError(
                    f"{self.path} has schema version {version}, expected "
                    f"{SCHEMA_VERSION} (written by an older version of the app). "
                    "Move it aside and start a new study database.")

    def close(self):
        with self._lock:
            try:
                self.conn.close()
            except sqlite3.Error:
                pass

    def _write(self, sql, params=()):
        with self._lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur

    # ---- participants ----
    def create_participant(self, condition):
        pid = uuid.uuid4().hex[:12]
        self._write(
            "INSERT INTO participants(pid, condition, started_at) VALUES (?,?,?)",
            (pid, condition, time.time()))
        return pid

    def condition_counts(self):
        """Number of started participants per condition (used for allocation)."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT condition, COUNT(*) FROM participants GROUP BY condition"
            ).fetchall()
        return {c: n for c, n in rows}

    def get_condition(self, pid):
        with self._lock:
            row = self.conn.execute(
                "SELECT condition FROM participants WHERE pid=?", (pid,)).fetchone()
        return row[0] if row else None

    def is_finished(self, pid):
        with self._lock:
            row = self.conn.execute(
                "SELECT finished_at IS NOT NULL FROM participants WHERE pid=?",
                (pid,)).fetchone()
        return bool(row and row[0])

    def finalize_participant(self, pid, demographics, responses):
        """Store the item-level answers and demographics and mark the
        participant as finished, in one transaction. Raises ValueError if the
        participant has already finished (double submission)."""
        with self._lock:
            if self.is_finished(pid):
                raise ValueError(f"participant {pid} already finished")
            try:
                self.conn.execute("BEGIN IMMEDIATE")
                self.conn.executemany(
                    "INSERT OR REPLACE INTO responses(pid, item_key, value) "
                    "VALUES (?,?,?)",
                    [(pid, k, int(v)) for k, v in responses.items()])
                self.conn.execute(
                    "UPDATE participants SET finished_at=?, age=?, gender=?, "
                    "country=?, shopping_freq=?, sustainability_attitude=?, "
                    "device=?, prior_exposure=? WHERE pid=?",
                    (time.time(),
                     demographics.get("age"),
                     demographics.get("gender"),
                     demographics.get("country"),
                     demographics.get("shopping_freq"),
                     demographics.get("sustainability_attitude"),
                     demographics.get("device"),
                     demographics.get("prior_exposure"),
                     pid))
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                raise

    # ---- impressions ----
    def record_impression(self, pid, task_id, item):
        eco = float(item["eco"])
        self._write(
            "INSERT OR REPLACE INTO impressions"
            "(pid, task_id, item_id, position, eco_score, was_green, explanation_type) "
            "VALUES (?,?,?,?,?,?,?)",
            (pid, task_id, str(item["item_id"]), int(item.get("position", 0)),
             eco, int(eco > TAU), item.get("explanation_type") or "none"))

    # ---- clicks ----
    def record_click(self, pid, task_id, item_id):
        """Returns 'recorded', 'duplicate' or 'not_shown'."""
        with self._lock:
            shown = self.conn.execute(
                "SELECT 1 FROM impressions WHERE pid=? AND task_id=? AND item_id=?",
                (pid, task_id, item_id)).fetchone()
            if not shown:
                return "not_shown"
            cur = self.conn.execute(
                "INSERT OR IGNORE INTO clicks(pid, task_id, item_id, clicked_at) "
                "VALUES (?,?,?,?)",
                (pid, task_id, item_id, time.time()))
            self.conn.commit()
            return "recorded" if cur.rowcount == 1 else "duplicate"

    # ---- dump ----
    def as_dataframes(self):
        import pandas as pd
        with self._lock:
            return {t: pd.read_sql_query(f"SELECT * FROM {t}", self.conn)
                    for t in ("participants", "impressions", "clicks", "responses")}
