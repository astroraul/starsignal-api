"""
database.py — SQLite models and session management
"""
from __future__ import annotations
import sqlite3
import secrets
import hashlib
from datetime import datetime, date
from pathlib import Path
from contextlib import contextmanager
from typing import Optional
from api.config import settings


DB_PATH = settings.DATABASE_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    email           TEXT UNIQUE NOT NULL,
    api_key         TEXT UNIQUE NOT NULL,
    api_key_hash    TEXT UNIQUE NOT NULL,
    tier            TEXT NOT NULL DEFAULT 'free',
    stripe_customer_id TEXT,
    stripe_sub_id   TEXT,
    created_at      TEXT NOT NULL,
    active          INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS usage (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id   INTEGER NOT NULL,
    date      TEXT NOT NULL,
    count     INTEGER NOT NULL DEFAULT 0,
    UNIQUE(user_id, date),
    FOREIGN KEY(user_id) REFERENCES users(id)
);

CREATE TABLE IF NOT EXISTS jobs (
    id          TEXT PRIMARY KEY,
    user_id     INTEGER NOT NULL,
    toi_id      TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'queued',
    options     TEXT NOT NULL DEFAULT '{}',
    result      TEXT,
    error       TEXT,
    created_at  TEXT NOT NULL,
    finished_at TEXT,
    FOREIGN KEY(user_id) REFERENCES users(id)
);
"""


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db() -> None:
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = get_connection()
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()


@contextmanager
def db():
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ─── User helpers ────────────────────────────────────────────────────────────

def _hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def create_user(email: str) -> dict:
    """Create a new user and return their plain-text API key (shown once)."""
    key = "ss_" + secrets.token_urlsafe(32)
    key_hash = _hash_key(key)
    now = datetime.utcnow().isoformat()
    with db() as conn:
        conn.execute(
            "INSERT INTO users (email, api_key, api_key_hash, tier, created_at) VALUES (?,?,?,?,?)",
            (email, key, key_hash, "free", now),
        )
    return {"email": email, "api_key": key, "tier": "free"}


def get_user_by_key(api_key: str) -> dict | None:
    key_hash = _hash_key(api_key)
    with db() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE api_key_hash=? AND active=1", (key_hash,)
        ).fetchone()
    return dict(row) if row else None


def get_user_by_email(email: str) -> dict | None:
    with db() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE email=?", (email,)
        ).fetchone()
    return dict(row) if row else None


def get_user_by_stripe_customer(customer_id: str) -> dict | None:
    with db() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE stripe_customer_id=?", (customer_id,)
        ).fetchone()
    return dict(row) if row else None


def update_user_tier(user_id: int, tier: str, customer_id: str = None, sub_id: str = None):
    with db() as conn:
        conn.execute(
            "UPDATE users SET tier=?, stripe_customer_id=COALESCE(?,stripe_customer_id), "
            "stripe_sub_id=COALESCE(?,stripe_sub_id) WHERE id=?",
            (tier, customer_id, sub_id, user_id),
        )


# ─── Usage helpers ───────────────────────────────────────────────────────────

def get_usage_today(user_id: int) -> int:
    today = date.today().isoformat()
    with db() as conn:
        row = conn.execute(
            "SELECT count FROM usage WHERE user_id=? AND date=?", (user_id, today)
        ).fetchone()
    return row["count"] if row else 0


def increment_usage(user_id: int) -> int:
    today = date.today().isoformat()
    with db() as conn:
        conn.execute(
            "INSERT INTO usage (user_id, date, count) VALUES (?,?,1) "
            "ON CONFLICT(user_id, date) DO UPDATE SET count=count+1",
            (user_id, today),
        )
        row = conn.execute(
            "SELECT count FROM usage WHERE user_id=? AND date=?", (user_id, today)
        ).fetchone()
    return row["count"]


# ─── Job helpers ─────────────────────────────────────────────────────────────

def create_job(user_id: int, toi_id: str, options: str) -> str:
    job_id = secrets.token_urlsafe(12)
    now = datetime.utcnow().isoformat()
    with db() as conn:
        conn.execute(
            "INSERT INTO jobs (id, user_id, toi_id, status, options, created_at) VALUES (?,?,?,?,?,?)",
            (job_id, user_id, toi_id, "queued", options, now),
        )
    return job_id


def update_job(job_id: str, status: str, result: str = None, error: str = None):
    now = datetime.utcnow().isoformat()
    with db() as conn:
        conn.execute(
            "UPDATE jobs SET status=?, result=?, error=?, finished_at=? WHERE id=?",
            (status, result, error, now if status in ("done", "error") else None, job_id),
        )


def get_job(job_id: str, user_id: int) -> dict | None:
    with db() as conn:
        row = conn.execute(
            "SELECT * FROM jobs WHERE id=? AND user_id=?", (job_id, user_id)
        ).fetchone()
    return dict(row) if row else None
