"""SQLite storage: users, scans, evidence files and the audit log (one file, easy to snapshot)."""
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("SENTINEL_DATA_DIR", HERE / "data"))
DB_PATH = DATA_DIR / "sentinel.db"

ROLES = ("admin", "analyst", "operative")
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_change_hook = None


def set_change_hook(fn):
    """Called after every write; used to schedule the Cloudflare snapshot."""
    global _change_hook
    _change_hook = fn


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def conn(write: bool = False):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH, timeout=30)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    try:
        yield c
        if write:
            c.commit()
    finally:
        c.close()
    if write and _change_hook:
        _change_hook()


def init_db():
    with conn(write=True) as c:
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS users(
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              email TEXT UNIQUE NOT NULL,
              operative_id TEXT UNIQUE,
              password_hash TEXT NOT NULL,
              role TEXT NOT NULL DEFAULT 'operative',
              is_active INTEGER NOT NULL DEFAULT 1,
              created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS scans(
              id TEXT PRIMARY KEY,
              user_id INTEGER NOT NULL REFERENCES users(id),
              file_name TEXT NOT NULL,
              media_type TEXT NOT NULL,
              sha256 TEXT NOT NULL,
              size_bytes INTEGER NOT NULL,
              verdict TEXT NOT NULL,
              risk_score REAL NOT NULL,
              confidence REAL NOT NULL,
              needs_review INTEGER NOT NULL DEFAULT 0,
              result_json TEXT NOT NULL,
              created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS evidence(
              scan_id TEXT PRIMARY KEY REFERENCES scans(id) ON DELETE CASCADE,
              data BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS audit_log(
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              user_id INTEGER,
              action TEXT NOT NULL,
              details TEXT,
              created_at TEXT NOT NULL);
            """
        )


# ------------------------------------------------------------------ users
def _hash(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)
    return f"{salt.hex()}${digest.hex()}"


def _check(password: str, stored: str) -> bool:
    salt_hex, digest_hex = stored.split("$")
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), 200_000)
    return hmac.compare_digest(digest.hex(), digest_hex)


def user_count() -> int:
    with conn() as c:
        return c.execute("SELECT COUNT(*) FROM users").fetchone()[0]


def create_user(email: str, password: str, operative_id: str = ""):
    """Returns (user, error). The very first account becomes the admin."""
    email = (email or "").strip().lower()
    operative_id = (operative_id or "").strip().upper() or None
    if not _EMAIL.match(email):
        return None, "Enter a valid email address."
    if len(password or "") < 8:
        return None, "Password must be at least 8 characters."
    try:
        with conn(write=True) as c:
            role = "admin" if c.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0 else "operative"
            cur = c.execute(
                "INSERT INTO users(email, operative_id, password_hash, role, created_at) VALUES(?,?,?,?,?)",
                (email, operative_id, _hash(password), role, _now()),
            )
            user_id = cur.lastrowid
    except sqlite3.IntegrityError:
        return None, "That email or operative ID is already registered."
    audit(user_id, "register", f"role={role}")
    return get_user(user_id), None


def get_user(user_id: int):
    with conn() as c:
        row = c.execute("SELECT id, email, operative_id, role, is_active, created_at FROM users WHERE id=?",
                        (user_id,)).fetchone()
    return dict(row) if row else None


def authenticate(email: str, password: str):
    with conn() as c:
        row = c.execute("SELECT * FROM users WHERE email=?", ((email or "").strip().lower(),)).fetchone()
    if not row or not row["is_active"] or not _check(password or "", row["password_hash"]):
        return None
    return get_user(row["id"])


def list_users():
    with conn() as c:
        rows = c.execute("SELECT id, email, operative_id, role, is_active, created_at FROM users ORDER BY id").fetchall()
    return [dict(r) for r in rows]


def update_user(user_id: int, role: str = None, is_active: bool = None):
    with conn(write=True) as c:
        if role in ROLES:
            c.execute("UPDATE users SET role=? WHERE id=?", (role, user_id))
        if is_active is not None:
            c.execute("UPDATE users SET is_active=? WHERE id=?", (int(is_active), user_id))


# ------------------------------------------------------------------ scans
def add_scan(user_id: int, result: dict, data: bytes) -> str:
    scan_id = "SCAN_" + uuid.uuid4().hex[:10].upper()
    with conn(write=True) as c:
        c.execute(
            "INSERT INTO scans(id, user_id, file_name, media_type, sha256, size_bytes, verdict, risk_score, "
            "confidence, needs_review, result_json, created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (scan_id, user_id, result["file_name"], result["media_type"], result["sha256"], result["size_bytes"],
             result["verdict"], result["risk_score"], result["confidence"], int(result["needs_review"]),
             json.dumps(result), _now()),
        )
        c.execute("INSERT INTO evidence(scan_id, data) VALUES(?,?)", (scan_id, data))
    return scan_id


def list_scans(user_id: int = None, limit: int = 1000):
    sql = ("SELECT s.id, s.file_name, s.media_type, s.verdict, s.risk_score, s.confidence, s.needs_review, "
           "s.sha256, s.size_bytes, s.created_at, u.email AS owner FROM scans s JOIN users u ON u.id = s.user_id")
    args = []
    if user_id is not None:
        sql += " WHERE s.user_id = ?"
        args.append(user_id)
    sql += " ORDER BY s.created_at DESC, s.rowid DESC LIMIT ?"
    args.append(limit)
    with conn() as c:
        return [dict(r) for r in c.execute(sql, args).fetchall()]


def get_scan(scan_id: str):
    with conn() as c:
        row = c.execute("SELECT s.*, u.email AS owner FROM scans s JOIN users u ON u.id = s.user_id WHERE s.id=?",
                        (scan_id,)).fetchone()
    if not row:
        return None
    out = json.loads(row["result_json"])
    out.update(scan_id=row["id"], owner=row["owner"], created_at=row["created_at"], user_id=row["user_id"])
    return out


def get_evidence(scan_id: str):
    with conn() as c:
        row = c.execute("SELECT data FROM evidence WHERE scan_id=?", (scan_id,)).fetchone()
    return bytes(row["data"]) if row else None


def stats(user_id: int = None) -> dict:
    sql, args = "SELECT verdict, COUNT(*) AS n FROM scans", []
    if user_id is not None:
        sql += " WHERE user_id = ?"
        args.append(user_id)
    sql += " GROUP BY verdict"
    with conn() as c:
        counts = {r["verdict"]: r["n"] for r in c.execute(sql, args).fetchall()}
    counts["TOTAL"] = sum(counts.values())
    return counts


# ------------------------------------------------------------------ audit
def audit(user_id, action: str, details: str = ""):
    with conn(write=True) as c:
        c.execute("INSERT INTO audit_log(user_id, action, details, created_at) VALUES(?,?,?,?)",
                  (user_id, action, details, _now()))


def list_audit(limit: int = 300):
    with conn() as c:
        rows = c.execute("SELECT a.id, a.created_at, COALESCE(u.email, 'system') AS user, a.action, a.details "
                         "FROM audit_log a LEFT JOIN users u ON u.id = a.user_id ORDER BY a.id DESC LIMIT ?",
                         (limit,)).fetchall()
    return [dict(r) for r in rows]


def db_size_bytes() -> int:
    return DB_PATH.stat().st_size if DB_PATH.exists() else 0
