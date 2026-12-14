"""SQLite storage for Sentinel Care (Person 3). One file: sentinel.db."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time

DB_PATH = os.environ.get("SENTINEL_DB", os.path.join(os.path.dirname(__file__), "..", "sentinel.db"))

_lock = threading.Lock()
_conn: sqlite3.Connection | None = None


def conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        init()
    return _conn


def init() -> None:
    c = _conn
    c.executescript("""
    CREATE TABLE IF NOT EXISTS patients (
        patient_id TEXT PRIMARY KEY, name TEXT, bed TEXT, created_at REAL);
    CREATE TABLE IF NOT EXISTS baselines (
        patient_id TEXT, modality TEXT, feature TEXT, mean REAL, std REAL,
        recorded_at REAL, PRIMARY KEY (patient_id, modality, feature));
    CREATE TABLE IF NOT EXISTS thresholds (
        patient_id TEXT, modality TEXT, threshold REAL, updated_at REAL,
        PRIMARY KEY (patient_id, modality));
    CREATE TABLE IF NOT EXISTS threshold_changes (
        id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id TEXT, modality TEXT,
        old REAL, new REAL, reason TEXT, changed_at REAL);
    CREATE TABLE IF NOT EXISTS alerts (
        id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id TEXT, timestamp REAL,
        level TEXT, scores TEXT, reasons TEXT, triggered TEXT);
    CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id TEXT, alert_timestamp REAL,
        feedback TEXT, created_at REAL);
    """)
    c.commit()


def _exec(sql: str, args: tuple = ()) -> None:
    with _lock:
        conn().execute(sql, args)
        conn().commit()


def _query(sql: str, args: tuple = ()) -> list[dict]:
    with _lock:
        return [dict(r) for r in conn().execute(sql, args).fetchall()]


# --- patients ---------------------------------------------------------------
def upsert_patient(pid: str, name: str, bed: str) -> None:
    _exec("INSERT OR IGNORE INTO patients VALUES (?,?,?,?)", (pid, name, bed, time.time()))


def list_patients() -> list[dict]:
    return _query("SELECT * FROM patients ORDER BY bed, patient_id")


# --- baselines --------------------------------------------------------------
def save_baseline(pid: str, stats: dict) -> None:
    """stats = {modality: {feature: (mean, std)}} - replaces the old baseline."""
    now = time.time()
    with _lock:
        c = conn()
        c.execute("DELETE FROM baselines WHERE patient_id=?", (pid,))
        for mod, feats in stats.items():
            for feat, (mean, std) in feats.items():
                c.execute("INSERT INTO baselines VALUES (?,?,?,?,?,?)",
                          (pid, mod, feat, mean, std, now))
        c.commit()


def load_baseline(pid: str) -> dict:
    out: dict = {}
    for r in _query("SELECT * FROM baselines WHERE patient_id=?", (pid,)):
        out.setdefault(r["modality"], {})[r["feature"]] = (r["mean"], r["std"])
    return out


# --- thresholds -------------------------------------------------------------
def load_thresholds(pid: str) -> dict:
    return {r["modality"]: r["threshold"]
            for r in _query("SELECT * FROM thresholds WHERE patient_id=?", (pid,))}


def set_threshold(pid: str, modality: str, old: float, new: float, reason: str) -> None:
    now = time.time()
    with _lock:
        c = conn()
        c.execute("INSERT OR REPLACE INTO thresholds VALUES (?,?,?,?)", (pid, modality, new, now))
        c.execute("INSERT INTO threshold_changes (patient_id, modality, old, new, reason, changed_at) "
                  "VALUES (?,?,?,?,?,?)", (pid, modality, old, new, reason, now))
        c.commit()


def clear_thresholds(pid: str) -> None:
    _exec("DELETE FROM thresholds WHERE patient_id=?", (pid,))


# --- alerts + feedback ------------------------------------------------------
def save_alert(pid: str, ts: float, level: str, scores: dict, reasons: list, triggered: list) -> None:
    _exec("INSERT INTO alerts (patient_id, timestamp, level, scores, reasons, triggered) "
          "VALUES (?,?,?,?,?,?)",
          (pid, ts, level, json.dumps(scores), json.dumps(reasons), json.dumps(triggered)))


def list_alerts(pid: str, limit: int = 50) -> list[dict]:
    rows = _query("SELECT * FROM alerts WHERE patient_id=? ORDER BY timestamp DESC LIMIT ?", (pid, limit))
    for r in rows:
        for k in ("scores", "reasons", "triggered"):
            r[k] = json.loads(r[k]) if r[k] else []
    fb = {r["alert_timestamp"]: r["feedback"]
          for r in _query("SELECT * FROM feedback WHERE patient_id=?", (pid,))}
    for r in rows:
        r["feedback"] = fb.get(r["timestamp"])
    return rows


def get_alert(pid: str, ts: float | None) -> dict | None:
    rows = list_alerts(pid, 200)
    if not rows:
        return None
    if ts is None:
        return rows[0]
    return min(rows, key=lambda r: abs(r["timestamp"] - ts))


def save_feedback(pid: str, alert_ts: float, feedback: str) -> None:
    _exec("INSERT INTO feedback (patient_id, alert_timestamp, feedback, created_at) VALUES (?,?,?,?)",
          (pid, alert_ts, feedback, time.time()))
