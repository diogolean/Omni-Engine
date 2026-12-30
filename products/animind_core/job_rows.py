"""Render jobs shared by every instance, in the spend ledger's Postgres.

Used only with ``ANIMIND_SERVERLESS=1``. A claim is one conditional ``UPDATE``,
so two instances cannot render, or pay for, the same job.
"""
from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from typing import Any, Iterator

from . import serverless
from .spend import ledger

_READY: set[str] = set()
_LOCK = threading.Lock()
_TABLE = """
CREATE TABLE IF NOT EXISTS animind_core_jobs (
  id text PRIMARY KEY,
  owner text NOT NULL,
  status text NOT NULL,
  public text NOT NULL,
  task text NOT NULL,
  dispatches integer NOT NULL DEFAULT 0,
  dispatched_at timestamptz,
  lease_until timestamptz,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
)
"""


@contextmanager
def _session() -> Iterator[Any]:
    schema = ledger.schema_name()
    try:
        with ledger.connect() as conn:
            with _LOCK:
                if schema not in _READY:
                    conn.execute(_TABLE)
                    conn.commit()
                    _READY.add(schema)
            yield conn
    except ledger.LedgerUnavailable:
        raise
    except Exception as exc:
        raise ledger.LedgerUnavailable() from exc


def create(job: dict[str, Any], owner: str, task: dict[str, Any]) -> None:
    with _session() as conn:
        conn.execute(
            "INSERT INTO animind_core_jobs (id, owner, status, public, task) VALUES (%s, %s, %s, %s, %s)",
            (job["id"], owner, job["status"], _dump(job), _dump(task)),
        )
        conn.commit()


def save(job: dict[str, Any]) -> None:
    with _session() as conn:
        conn.execute(
            "UPDATE animind_core_jobs SET status = %s, public = %s, updated_at = now() WHERE id = %s",
            (job["status"], _dump(job), job["id"]),
        )
        conn.commit()


def claim(job_id: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Take a queued job. ``None`` when it is unknown or someone else has it."""
    with _session() as conn:
        row = conn.execute(
            """
            UPDATE animind_core_jobs
            SET status = 'running', lease_until = now() + make_interval(secs => %s), updated_at = now()
            WHERE id = %s AND status = 'queued'
            RETURNING public, task
            """,
            (serverless.LEASE_S, job_id),
        ).fetchone()
        conn.commit()
    return None if row is None else (json.loads(row[0]), json.loads(row[1]))


def take_dispatch(job_id: str) -> bool:
    """Whether this caller should offer the queued job to a worker now."""
    with _session() as conn:
        row = conn.execute(
            """
            UPDATE animind_core_jobs SET dispatches = dispatches + 1, dispatched_at = now()
            WHERE id = %s AND status = 'queued' AND dispatches < %s
              AND (dispatched_at IS NULL OR dispatched_at < now() - make_interval(secs => %s))
            RETURNING id
            """,
            (job_id, serverless.MAX_DISPATCHES, serverless.REDISPATCH_S),
        ).fetchone()
        conn.commit()
    return row is not None


def read(job_id: str, owner: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """The owner's job. A job its worker can no longer finish is stored as failed."""
    with _session() as conn:
        row = conn.execute(
            """
            SELECT public, task,
              CASE
                WHEN status = 'running' AND lease_until < now() THEN 'render exceeded the host time limit'
                WHEN status = 'queued' AND dispatches >= %s
                  AND dispatched_at < now() - make_interval(secs => %s) THEN 'no worker accepted the render'
              END
            FROM animind_core_jobs WHERE id = %s AND owner = %s
            """,
            (serverless.MAX_DISPATCHES, serverless.REDISPATCH_S, job_id, owner),
        ).fetchone()
        conn.rollback()
    if row is None:
        return None
    job = json.loads(row[0])
    if row[2]:
        job |= {"status": "failed", "error": row[2]}
        save(job)
    return job, json.loads(row[1])


def _dump(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False)
