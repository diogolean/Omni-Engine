"""Aiwake debates that outlive one Vercel request.

``POST`` stores the request and returns a job id. A second request runs the
debate. The caller polls until the job is done or failed. The store follows
the character-job table from the serverless build jobs.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from typing import Any

from . import objects, serverless, settings
from .spend import ledger

_LOCK = threading.Lock()
_WORKER = threading.Lock()
_MEMORY: dict[str, dict[str, Any]] = {}
_READY: set[str] = set()
_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
_NAME = re.compile(r"^[\w][\w .,'’:-]{0,79}$", re.UNICODE)
_LEAK = re.compile(r"@|\\|users/|api[_-]?key|secret", re.I)
_TABLE = """
CREATE TABLE IF NOT EXISTS animind_core_aiwake_jobs (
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


def read_request(body: dict[str, Any]) -> dict[str, Any]:
    if body.get("format") == "rap_battle":
        raise ValueError("format_unsupported")
    if body.get("format") not in {"debate", "battle"}:
        raise ValueError("format")
    theme = body.get("theme")
    if not isinstance(theme, str) or not theme.strip() or len(theme.strip()) > 200 or _LEAK.search(theme):
        raise ValueError("theme")
    language = body.get("language")
    if language not in {"pt-BR", "en-US"}:
        raise ValueError("language")
    raw = body.get("characters")
    if not isinstance(raw, list) or len(raw) != 2:
        raise ValueError("characters")
    characters = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("characters")
        cid = str(item.get("id") or "").strip()
        name = str(item.get("name") or "").strip()
        kind = item.get("kind")
        if not _ID.match(cid) or not _NAME.match(name) or kind not in {"library", "catalog"} or _LEAK.search(name):
            raise ValueError("characters")
        characters.append({"id": cid, "name": name, "kind": kind})
    if characters[0]["id"] == characters[1]["id"]:
        raise ValueError("characters")
    return {
        "characters": characters,
        "theme": theme.strip(),
        "format": body["format"],
        "language": language,
    }


def submit(body: dict[str, Any], owner_id: str, base_url: str) -> dict[str, Any]:
    from .spend.guard import current, pack_frame

    frame = current()
    if frame is None:
        raise RuntimeError("an aiwake job needs a spend frame")
    request = read_request(body)
    job_id = "ajob_" + uuid.uuid4().hex[:12]
    frame.job_id = job_id
    job = {"id": job_id, "status": "queued", "progress": 0.0, "stage": "script"}
    _insert(job, owner_id, {
        "body": request, "baseUrl": base_url, "frame": pack_frame(frame), "owner": owner_id,
    })
    _offer(job_id, base_url)
    return _public(job)


def run_now(body: dict[str, Any], owner_id: str, base_url: str) -> dict[str, Any]:
    """Hosts that are not serverless finish the debate inside the POST."""
    queued = submit(body, owner_id, base_url)
    run(queued["id"])
    found = get(queued["id"], owner_id)
    return found or queued


def get(job_id: str, owner_id: str | None) -> dict[str, Any] | None:
    if not owner_id or not job_id:
        return None
    found = _read(job_id, owner_id)
    if found is None:
        return None
    job, task = found
    if job["status"] == "queued" and serverless.enabled():
        _offer(job_id, task["baseUrl"])
    if job.get("status") == "running" and _heartbeat_stale(job):
        kept = job.get("result") if isinstance(job.get("result"), dict) else None
        script = list((kept or {}).get("script") or [])
        job.update(status="failed", reason="worker_lost", code="worker_lost", error="worker_lost")
        if script:
            job["result"] = kept
        _save(job)
    public = _public(job)
    public["cost"] = _cost(job_id)
    return public


def run(job_id: str) -> str:
    """Write one queued debate inside the current request. ``busy`` leaves it queued."""
    from .spend.guard import frame_scope, reopen_frame

    if not _WORKER.acquire(blocking=False):
        return "busy"
    try:
        claimed = _claim(job_id)
        if claimed is None:
            return "skipped"
        job, task = claimed
        frame = reopen_frame(task["frame"])
        job["heartbeatAt"] = time.time()
        _save(job)
        try:
            with frame_scope(frame):
                result = _build(job_id, task, job)
            job.update(status="done", progress=1.0, stage="episode", result=result, heartbeatAt=time.time())
            job.pop("reason", None)
        except Exception as exc:  # noqa: BLE001 — the poll reads the failure
            _fail(job, task, exc)
        _save(job)
        return "ran"
    finally:
        _WORKER.release()


def _build(job_id: str, task: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
    from . import aiwake_live

    deadline = time.monotonic() + aiwake_live.WORKER_BUDGET_S
    request = task["body"]
    if not aiwake_live.live_writer():
        raise aiwake_live.WriterNotConfigured()

    def progress(lines: list[dict[str, Any]]) -> None:
        job.update(
            status="running",
            stage="script",
            progress=min(0.85, 0.15 + 0.1 * len(lines)),
            heartbeatAt=time.time(),
            result=_script_result(request, lines, writer="deepseek", live=True, model=_model(), video_url=None, episode="script"),
        )
        _save(job)

    def beat() -> None:
        job["heartbeatAt"] = time.time()
        _save(job)

    stop = threading.Event()

    def pulse() -> None:
        while not stop.wait(HEARTBEAT_EVERY_S):
            beat()

    beat()
    pulse_thread = threading.Thread(target=pulse, daemon=True)
    pulse_thread.start()
    try:
        written = aiwake_live.write_script(request, deadline, on_progress=progress)
    finally:
        stop.set()
        pulse_thread.join(timeout=1.0)
    video_url = None
    episode = "script"
    folder = settings.data_dir() / "users" / task["owner"] / "aiwake" / job_id
    job.update(stage="episode", heartbeatAt=time.time())
    _save(job)
    try:
        video = aiwake_live.run_episode(request, folder, deadline, on_heartbeat=beat)
    except TimeoutError as exc:
        raise aiwake_live.PartialScript(
            written["lines"], writer=written["writer"], live=written["live"], model=written["model"],
        ) from exc
    except Exception:  # noqa: BLE001 — the script is the job; the reel is optional
        video = None
    if aiwake_live.remaining_s(deadline) <= 0 and video is None:
        raise aiwake_live.PartialScript(
            written["lines"], writer=written["writer"], live=written["live"], model=written["model"],
        )
    if video is not None and video.is_file():
        dest = folder / "episode.mp4"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if video.resolve() != dest.resolve():
            dest.write_bytes(video.read_bytes())
        objects.push_file(dest)
        video_url = f"/v1/files/users/{task['owner']}/aiwake/{job_id}/episode.mp4"
        episode = "video"
    script_path = folder / "script.json"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(json.dumps(written["lines"], ensure_ascii=False), encoding="utf-8")
    objects.push_file(script_path)
    return _script_result(
        request, written["lines"], writer=written["writer"], live=written["live"],
        model=written["model"], video_url=video_url, episode=episode,
    )


def _script_result(
    request: dict[str, Any],
    lines: list[dict[str, Any]],
    *,
    writer: str,
    live: bool,
    model: str,
    video_url: str | None,
    episode: str,
) -> dict[str, Any]:
    return {
        "format": request["format"],
        "theme": request["theme"],
        "language": request["language"],
        "characters": request["characters"],
        "script": lines,
        "videoUrl": video_url,
        "writer": writer,
        "live": live,
        "episode": episode,
        "model": model,
    }


def _fail(job: dict[str, Any], task: dict[str, Any], exc: Exception) -> None:
    from . import aiwake_live

    request = task["body"]
    job["heartbeatAt"] = time.time()
    if isinstance(exc, aiwake_live.WriterNotConfigured):
        job.update(
            status="failed",
            reason="writer_not_configured",
            code="writer_not_configured",
            error="writer_not_configured",
            result={"writer": aiwake_live.writer_name(), "live": False, "script": []},
        )
        return
    lines = []
    writer = "deepseek"
    live = True
    model = _model()
    if isinstance(exc, aiwake_live.PartialScript):
        lines = exc.lines
        writer = exc.writer
        live = exc.live
        model = exc.model
    elif isinstance(job.get("result"), dict):
        lines = list(job["result"].get("script") or [])
        writer = str(job["result"].get("writer") or writer)
        live = bool(job["result"].get("live"))
        model = str(job["result"].get("model") or model)
    timed_out = isinstance(exc, (aiwake_live.PartialScript, TimeoutError)) or "budget" in str(exc)
    if timed_out and lines:
        job.update(
            status="partial",
            reason="deadline",
            code="deadline",
            error="deadline",
            progress=min(0.95, float(job.get("progress") or 0.5)),
            result=_script_result(request, lines, writer=writer, live=live, model=model, video_url=None, episode="script"),
        )
        return
    code = getattr(exc, "block", None) or ("deadline" if timed_out else type(exc).__name__)
    job.update(
        status="failed",
        reason=str(code)[:80],
        code=str(code)[:80],
        error=(str(exc) or type(exc).__name__)[:300],
    )
    if lines:
        job["result"] = _script_result(
            request, lines, writer=writer, live=live, model=model, video_url=None, episode="script",
        )


def _model() -> str:
    from .llm_providers import DEEPSEEK_MODEL

    return (os.getenv("DEEPSEEK_MODEL") or DEEPSEEK_MODEL).strip()


HEARTBEAT_STALE_S = 60.0
HEARTBEAT_EVERY_S = 15.0


def _heartbeat_stale(job: dict[str, Any]) -> bool:
    beat = job.get("heartbeatAt")
    if not isinstance(beat, (int, float)):
        return False
    return time.time() - float(beat) > HEARTBEAT_STALE_S


def _cost(job_id: str) -> dict[str, Any]:
    """Real ledger cost. reported_micro wins, estimated_micro is the fallback. Nothing called is 0."""
    from .spend.guard import ref_hash
    from .spend.prices import micro_to_cents

    rows = ledger.rows_for_job(ref_hash(job_id) or "")
    if not rows:
        return {"costCents": 0, "currency": "USD", "source": None}
    total = 0
    source = None
    saw = False
    for row in rows:
        reported = row.get("reported_micro")
        estimated = row.get("estimated_micro")
        micro = reported if reported is not None else estimated
        if micro is None:
            continue
        saw = True
        total += int(micro)
        source = "reported" if reported is not None else (source or "estimated")
        if reported is not None:
            source = "reported"
    if not saw:
        return {"costCents": None, "currency": None, "source": None}
    return {"costCents": micro_to_cents(total), "currency": "USD", "source": source}


def _memory() -> bool:
    return (os.getenv("ANIMIND_JOB_STORE") or "").strip() == "memory"


def _public(job: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in job.items() if not key.startswith("_")}


def _offer(job_id: str, base_url: str) -> None:
    if serverless.enabled() and _take_dispatch(job_id):
        serverless.dispatch(job_id, base_url, path=f"/v1/internal/aiwake-jobs/{job_id}/run")


def _insert(job: dict[str, Any], owner_id: str, task: dict[str, Any]) -> None:
    if _memory():
        with _LOCK:
            _MEMORY[job["id"]] = {"owner": owner_id, "job": job, "task": task, "dispatches": 0}
        return
    with _session() as conn:
        conn.execute(
            "INSERT INTO animind_core_aiwake_jobs (id, owner, status, public, task) VALUES (%s, %s, %s, %s, %s)",
            (job["id"], owner_id, job["status"], _dump(job), _dump(task)),
        )
        conn.commit()


def _claim(job_id: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if _memory():
        with _LOCK:
            row = _MEMORY.get(job_id)
            if row is None or row["job"]["status"] != "queued":
                return None
            row["job"] = row["job"] | {"status": "running", "progress": 0.4, "stage": "script"}
            return dict(row["job"]), row["task"]
    with _session() as conn:
        row = conn.execute(
            """
            UPDATE animind_core_aiwake_jobs
            SET status = 'running', lease_until = now() + make_interval(secs => %s), updated_at = now()
            WHERE id = %s AND status = 'queued'
            RETURNING public, task
            """,
            (serverless.LEASE_S, job_id),
        ).fetchone()
        conn.commit()
    if row is None:
        return None
    job = json.loads(row[0])
    job.update(status="running", progress=0.4, stage="script")
    return job, json.loads(row[1])


def _save(job: dict[str, Any]) -> None:
    if _memory():
        with _LOCK:
            row = _MEMORY.get(job["id"])
            if row is not None:
                row["job"] = job
        return
    with _session() as conn:
        conn.execute(
            "UPDATE animind_core_aiwake_jobs SET status = %s, public = %s, updated_at = now() WHERE id = %s",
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
            UPDATE animind_core_aiwake_jobs SET dispatches = dispatches + 1, dispatched_at = now()
            WHERE id = %s AND status = 'queued' AND dispatches < %s
              AND (dispatched_at IS NULL OR dispatched_at < now() - make_interval(secs => %s))
            RETURNING id
            """,
            (job_id, serverless.MAX_DISPATCHES, serverless.REDISPATCH_S),
        ).fetchone()
        conn.commit()
    return row is not None


def _read(job_id: str, owner_id: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if _memory():
        with _LOCK:
            row = _MEMORY.get(job_id)
            if row is None or row["owner"] != owner_id:
                return None
            return dict(row["job"]), row["task"]
    with _session() as conn:
        row = conn.execute(
            """
            SELECT public, task,
              CASE
                WHEN status = 'running' AND lease_until < now() THEN 'aiwake debate exceeded the host time limit'
                WHEN status = 'queued' AND dispatches >= %s
                  AND dispatched_at < now() - make_interval(secs => %s) THEN 'no worker accepted the aiwake debate'
              END
            FROM animind_core_aiwake_jobs WHERE id = %s AND owner = %s
            """,
            (serverless.MAX_DISPATCHES, serverless.REDISPATCH_S, job_id, owner_id),
        ).fetchone()
        conn.rollback()
    if row is None:
        return None
    job = json.loads(row[0])
    if row[2]:
        kept = job.get("result") if isinstance(job.get("result"), dict) else None
        script = list((kept or {}).get("script") or [])
        if script:
            job |= {"status": "partial", "reason": "deadline", "code": "deadline", "error": row[2]}
        else:
            job |= {"status": "failed", "reason": "deadline", "code": "deadline", "error": row[2]}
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
