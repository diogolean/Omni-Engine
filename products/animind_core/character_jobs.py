"""Character and avatar builds that outlive one Vercel request.

``POST`` stores the request and returns a job id. A second request runs the
build. The browser polls until the job is done or failed. A host that is not
serverless keeps the old synchronous handlers.
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from typing import Any

from . import serverless
from .spend import ledger

_LOCK = threading.Lock()
_WORKER = threading.Lock()
_MEMORY: dict[str, dict[str, Any]] = {}
_READY: set[str] = set()
_TABLE = """
CREATE TABLE IF NOT EXISTS animind_core_character_jobs (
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


def _memory() -> bool:
    return (os.getenv("ANIMIND_JOB_STORE") or "").strip() == "memory"


def _public(job: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in job.items() if not key.startswith("_")}


def submit(kind: str, body: dict[str, Any], owner: str, base_url: str) -> dict[str, Any]:
    from .spend.guard import current, pack_frame

    frame = current()
    if frame is None:
        raise RuntimeError("a character job needs a spend frame")
    job_id = "cjob_" + uuid.uuid4().hex[:12]
    frame.job_id = job_id
    job = {"id": job_id, "requestId": job_id, "status": "queued", "kind": kind, "progress": 0.0}
    _insert(job, owner, {"kind": kind, "body": body, "baseUrl": base_url, "frame": pack_frame(frame), "owner": owner})
    _offer(job_id, base_url)
    return _public(job)


def get(job_id: str, owner: str | None) -> dict[str, Any] | None:
    if not owner or not job_id:
        return None
    found = _read(job_id, owner)
    if found is None:
        return None
    job, task = found
    if job["status"] == "queued":
        _offer(job_id, task["baseUrl"])
    return _public(job)


def run(job_id: str) -> str:
    """Build one queued job inside the current request. ``busy`` leaves it queued."""
    from .spend.guard import frame_scope, reopen_frame

    if not _WORKER.acquire(blocking=False):
        return "busy"
    try:
        claimed = _claim(job_id)
        if claimed is None:
            return "skipped"
        job, task = claimed
        frame = reopen_frame(task["frame"])
        try:
            with frame_scope(frame):
                result = _build(task)
            job.update(status="done", progress=1.0, result=result)
        except Exception as exc:  # noqa: BLE001 — the poll reads the failure
            job.update(status="failed", error=(str(exc) or type(exc).__name__)[:300], code=type(exc).__name__)
        _save(job)
        return "ran"
    finally:
        _WORKER.release()


def _build(task: dict[str, Any]) -> dict[str, Any]:
    if task["kind"] == "avatar":
        from . import admin_avatar

        built = admin_avatar.run(task["body"], task["owner"], task["baseUrl"])
        return admin_avatar.keep(task["owner"], built)
    from . import characters

    return characters.create_character(task["body"], task["baseUrl"])


def _offer(job_id: str, base_url: str) -> None:
    if _take_dispatch(job_id):
        serverless.dispatch(job_id, base_url, path=f"/v1/internal/character-jobs/{job_id}/run")


def _insert(job: dict[str, Any], owner: str, task: dict[str, Any]) -> None:
    if _memory():
        with _LOCK:
            _MEMORY[job["id"]] = {"owner": owner, "job": job, "task": task, "dispatches": 0}
        return
    with _session() as conn:
        conn.execute(
            "INSERT INTO animind_core_character_jobs (id, owner, status, public, task) VALUES (%s, %s, %s, %s, %s)",
            (job["id"], owner, job["status"], _dump(job), _dump(task)),
        )
        conn.commit()


def _claim(job_id: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if _memory():
        with _LOCK:
            row = _MEMORY.get(job_id)
            if row is None or row["job"]["status"] != "queued":
                return None
            row["job"] = row["job"] | {"status": "running"}
            return dict(row["job"]), row["task"]
    with _session() as conn:
        row = conn.execute(
            """
            UPDATE animind_core_character_jobs
            SET status = 'running', lease_until = now() + make_interval(secs => %s), updated_at = now()
            WHERE id = %s AND status = 'queued'
            RETURNING public, task
            """,
            (serverless.LEASE_S, job_id),
        ).fetchone()
        conn.commit()
    return None if row is None else (json.loads(row[0]), json.loads(row[1]))


def _save(job: dict[str, Any]) -> None:
    if _memory():
        with _LOCK:
            row = _MEMORY.get(job["id"])
            if row is not None:
                row["job"] = job
        return
    with _session() as conn:
        conn.execute(
            "UPDATE animind_core_character_jobs SET status = %s, public = %s, updated_at = now() WHERE id = %s",
            (job["status"], _dump(job), job["id"]),
        )
        conn.commit()


def _take_dispatch(job_id: str) -> bool:
    if _memory():
        with _LOCK:
            row = _MEMORY.get(job_id)
            if row is None or row["job"]["status"] != "queued" or row["dispatches"] >= serverless.MAX_DISPATCHES:
                return False
            row["dispatches"] += 1
            return True
    with _session() as conn:
        row = conn.execute(
            """
            UPDATE animind_core_character_jobs SET dispatches = dispatches + 1, dispatched_at = now()
            WHERE id = %s AND status = 'queued' AND dispatches < %s
              AND (dispatched_at IS NULL OR dispatched_at < now() - make_interval(secs => %s))
            RETURNING id
            """,
            (job_id, serverless.MAX_DISPATCHES, serverless.REDISPATCH_S),
        ).fetchone()
        conn.commit()
    return row is not None


def _read(job_id: str, owner: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if _memory():
        with _LOCK:
            row = _MEMORY.get(job_id)
            if row is None or row["owner"] != owner:
                return None
            return dict(row["job"]), row["task"]
    with _session() as conn:
        row = conn.execute(
            """
            SELECT public, task,
              CASE
                WHEN status = 'running' AND lease_until < now() THEN 'character build exceeded the host time limit'
                WHEN status = 'queued' AND dispatches >= %s
                  AND dispatched_at < now() - make_interval(secs => %s) THEN 'no worker accepted the character build'
              END
            FROM animind_core_character_jobs WHERE id = %s AND owner = %s
            """,
            (serverless.MAX_DISPATCHES, serverless.REDISPATCH_S, job_id, owner),
        ).fetchone()
        conn.rollback()
    if row is None:
        return None
    job = json.loads(row[0])
    if row[2]:
        job |= {"status": "failed", "error": row[2]}
        _save(job)
    return job, json.loads(row[1])


def _session():
    from contextlib import contextmanager

    @contextmanager
    def session():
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

    return session()


def _dump(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False)
