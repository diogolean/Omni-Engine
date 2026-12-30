"""Single-host ledger for when ``ANIMIND_SPEND_DATABASE_URL`` is not set.

Opt in with ``ANIMIND_SPEND_LEDGER=sqlite``. It applies the same rate,
concurrency and budget checks as the Postgres ledger, in one write-locked
transaction, and it survives a restart because it is a file under
``ANIMIND_DATA_DIR``. :mod:`ledger` refuses it on serverless hosts: each
instance would start its own empty book, and the cap would multiply.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

_LIVE = ("reserved", "succeeded", "uncertain", "not_charged")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
  id TEXT PRIMARY KEY, request_id TEXT NOT NULL, user_id TEXT NOT NULL, attempt_ref TEXT,
  job_ref TEXT, status TEXT NOT NULL, reserved_cents INTEGER, hold_scope TEXT, origin_ref TEXT,
  created_at TEXT NOT NULL, body TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS entries_job ON entries (job_ref);
CREATE TABLE IF NOT EXISTS holds (
  scope TEXT PRIMARY KEY, limit_cents INTEGER NOT NULL,
  reserved_cents INTEGER NOT NULL DEFAULT 0, settled_cents INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS replay (
  user_id TEXT NOT NULL, idempotency_key TEXT NOT NULL, body_hash TEXT NOT NULL,
  resource_id TEXT, status INTEGER NOT NULL, created_at TEXT NOT NULL,
  PRIMARY KEY (user_id, idempotency_key)
);
"""


def path() -> Path:
    from products.animind_core import settings  # noqa: PLC0415

    return settings.data_dir() / "spend" / "ledger.sqlite3"


@contextmanager
def _transaction() -> Iterator[sqlite3.Connection]:
    from .ledger import LedgerUnavailable  # noqa: PLC0415

    file = path()
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(file, timeout=30, isolation_level=None)
    except (OSError, sqlite3.Error) as exc:
        raise LedgerUnavailable() from exc
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(_SCHEMA)
        conn.execute("BEGIN IMMEDIATE")
        yield conn
        conn.execute("COMMIT")
    except sqlite3.Error as exc:
        raise LedgerUnavailable() from exc
    finally:
        conn.close()  # an open transaction is rolled back


def _now() -> datetime:
    return datetime.now(timezone.utc)


def ping() -> bool:
    from .ledger import LedgerUnavailable  # noqa: PLC0415

    try:
        with _transaction():
            return True
    except LedgerUnavailable:
        return False


def reserve(entry: dict[str, Any], cents: int, limits: Any, *, user_scope: str, origin_ref: str) -> str:
    now = _now()
    user = entry["user_id"]
    attempt_ref = entry.get("attempt_ref") or entry["id"]
    with _transaction() as conn:
        def count(where: str, *args: Any) -> int:
            return int(conn.execute(f"SELECT count(*) FROM entries WHERE {where}", args).fetchone()[0])

        if count(
            f"request_id = ? AND user_id = ? AND attempt_ref = ? AND status IN ({','.join('?' * len(_LIVE))})",
            entry.get("request_id") or "", user, attempt_ref, *_LIVE,
        ):
            return "replay"
        minute_ago = (now - timedelta(seconds=60)).isoformat()
        for column, value in (("user_id", user), ("origin_ref", origin_ref)):
            if count(f"{column} = ? AND hold_scope IS NOT NULL AND created_at > ?", value, minute_ago) >= limits.rate_per_min:
                return "rate"
        if count("status = 'reserved'") >= limits.concurrency:
            return "busy"
        for scope, limit in (("global", limits.budget_cents), (user_scope, limits.user_cents)):
            conn.execute(
                "INSERT INTO holds (scope, limit_cents) VALUES (?, ?) "
                "ON CONFLICT (scope) DO UPDATE SET limit_cents = excluded.limit_cents",
                (scope, limit),
            )
            used = conn.execute("SELECT reserved_cents + settled_cents FROM holds WHERE scope = ?", (scope,)).fetchone()[0]
            if used + cents > limit:
                return "budget"
        conn.execute(
            "UPDATE holds SET reserved_cents = reserved_cents + ? WHERE scope IN ('global', ?)", (cents, user_scope),
        )
        _insert(conn, entry | {
            "reserved_cents": cents, "status": "reserved", "origin_ref": origin_ref,
            "hold_scope": user_scope, "attempt_ref": attempt_ref,
        }, now)
    return "ok"


def insert_status(entry: dict[str, Any]) -> None:
    with _transaction() as conn:
        _insert(conn, entry, _now())


def _insert(conn: sqlite3.Connection, entry: dict[str, Any], now: datetime) -> None:
    conn.execute(
        "INSERT INTO entries (id, request_id, user_id, attempt_ref, job_ref, status, reserved_cents, "
        "hold_scope, origin_ref, created_at, body) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            entry["id"], entry["request_id"], entry["user_id"], entry.get("attempt_ref"), entry.get("job_ref"),
            entry["status"], entry.get("reserved_cents"), entry.get("hold_scope"), entry.get("origin_ref"),
            now.isoformat(), json.dumps(entry),
        ),
    )


def settle(entry_id: str, status: str, patch: dict[str, Any], *, keep: bool) -> None:
    with _transaction() as conn:
        row = conn.execute("SELECT status, reserved_cents, hold_scope, body FROM entries WHERE id = ?", (entry_id,)).fetchone()
        if row is None:
            return
        if row["status"] == "reserved":
            cents = int(row["reserved_cents"] or 0)
            conn.execute(
                "UPDATE holds SET reserved_cents = max(reserved_cents - ?, 0), settled_cents = settled_cents + ? "
                "WHERE scope IN ('global', ?)",
                (cents, cents if keep else 0, row["hold_scope"]),
            )
        body = json.loads(row["body"])
        body |= {key: value for key, value in patch.items() if value is not None and key in body}
        body["status"] = status
        conn.execute("UPDATE entries SET status = ?, body = ? WHERE id = ?", (status, json.dumps(body), entry_id))


def stale(before: datetime) -> list[str]:
    with _transaction() as conn:
        rows = conn.execute(
            "SELECT id FROM entries WHERE status = 'reserved' AND created_at < ?", (before.isoformat(),),
        ).fetchall()
    return [row["id"] for row in rows]


def rows_for_job(job_ref: str) -> list[dict[str, Any]]:
    with _transaction() as conn:
        rows = conn.execute("SELECT body FROM entries WHERE job_ref = ? ORDER BY created_at", (job_ref,)).fetchall()
    return [json.loads(row["body"]) for row in rows]


def admin_summary() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    keys = ("user_id", "operation", "provider", "model", "status")
    groups: dict[tuple, dict[str, Any]] = {}
    with _transaction() as conn:
        entries = conn.execute("SELECT created_at, body FROM entries ORDER BY created_at DESC").fetchall()
        held = conn.execute("SELECT * FROM holds ORDER BY scope").fetchall()
    for row in entries:
        body = json.loads(row["body"])
        day = row["created_at"][:10]
        group = groups.setdefault((day, *(body.get(key) for key in keys)), {
            "day": day, **{key: body.get(key) for key in keys}, "calls": 0,
            "estimated_micro": None, "reported_micro": None, "reserved_cents": None,
        })
        group["calls"] += 1
        for key in ("estimated_micro", "reported_micro", "reserved_cents"):
            if body.get(key) is not None:
                group[key] = (group[key] or 0) + body[key]
    return list(groups.values()), [{"currency": "USD", **dict(row)} for row in held]


def holds() -> dict[str, dict[str, int]]:
    with _transaction() as conn:
        rows = conn.execute("SELECT * FROM holds").fetchall()
    return {
        row["scope"]: {"reserved": row["reserved_cents"], "settled": row["settled_cents"], "limit": row["limit_cents"]}
        for row in rows
    }


def find_replay(user_id: str, key: str) -> tuple[str, str | None, int, datetime] | None:
    with _transaction() as conn:
        row = conn.execute(
            "SELECT * FROM replay WHERE user_id = ? AND idempotency_key = ?", (user_id, key),
        ).fetchone()
    if row is None:
        return None
    return row["body_hash"], row["resource_id"], row["status"], datetime.fromisoformat(row["created_at"])


def save_replay(user_id: str, key: str, body_hash: str, resource_id: str | None, status: int) -> None:
    with _transaction() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO replay VALUES (?, ?, ?, ?, ?, ?)",
            (user_id, key, body_hash, resource_id, status, _now().isoformat()),
        )
