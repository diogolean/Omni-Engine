"""Monologues of one to fifteen minutes: one script plan, many short renders, one join.

An episode is a row plus numbered parts. Part 0 writes the plan and adds one part
per chapter, each a render inside the host's time limit. The last part joins them.
Every part runs in its own request on a serverless host, or in a thread on a
normal one. A part is claimed with one conditional ``UPDATE`` and holds a lease
that its progress renews, so a dead worker is noticed, a failed part is tried
again alone, and a finished part is never run twice.
"""
from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
from PIL import Image

from . import (
    casting,
    characters,
    frameqa,
    languages,
    llm_providers,
    objects,
    owner,
    personas,
    render,
    scene,
    serverless,
    settings,
    soundtrack,
    styles,
    telemetry,
    titles,
)
from . import script as scripts
from .spend import contract, ledger
from .spend.guard import SpendDenied, current, frame_scope, pack_frame, ref_hash, reopen_frame

_LOG = logging.getLogger("animind_core")

MIN_S, MAX_S = 60.0, 900.0
MAX_SCRIPT_CHARS = 25_000
CHAPTER_CAP_S = 45.0
CHAPTER_FILL = 0.85  # a voice slower than planned still ends inside the host's limit
LEAD_S, TAIL_S = 0.2, 0.3  # silence around a seam inside the episode
TRIES = 2  # automatic attempts per part; POST /retry grants as many again
LEASE_S = 180.0  # longer than any step that cannot report progress
BEAT_S = 5.0
PARALLEL = 3  # chapters in flight on a serverless host; one instance renders one
CAMERAS = ("steady", "close", "wide", "build")
PLAN, CHAPTER, JOIN = "plan", "chapter", "join"
JOIN_N = 1000  # after any chapter
FASTEST_WORDS_PER_S = 4.2  # no voice reads faster, so a script over the limit at this pace is refused at once
WEIGHT = {PLAN: 0.03, CHAPTER: 0.90, JOIN: 0.07}
_ID = re.compile(r"^[a-f0-9]{12}$")


class WriterUnavailable(RuntimeError):
    """No script writer can run, and the request brought no script."""


class Stopped(RuntimeError):
    """This worker no longer holds its part: the episode was cancelled or the lease moved on."""


# ---------------------------------------------------------------- rows

_TABLES = (
    """
    CREATE TABLE IF NOT EXISTS animind_core_episodes (
      id text PRIMARY KEY,
      owner text NOT NULL,
      cancelled integer NOT NULL DEFAULT 0,
      doc text NOT NULL,
      created_at double precision NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS animind_core_episode_parts (
      episode_id text NOT NULL,
      n integer NOT NULL,
      kind text NOT NULL,
      status text NOT NULL,
      attempts integer NOT NULL DEFAULT 0,
      allowed integer NOT NULL,
      progress double precision NOT NULL DEFAULT 0,
      result text,
      error text,
      lease_until double precision,
      dispatches integer NOT NULL DEFAULT 0,
      dispatched_at double precision,
      PRIMARY KEY (episode_id, n)
    )
    """,
)
_COLUMNS = ("n", "kind", "status", "attempts", "allowed", "progress", "result", "error", "dispatches", "dispatched_at")
_READY: set[str] = set()
_LOCK = threading.Lock()


@contextmanager
def _transaction() -> Iterator[Callable[..., Any]]:
    """``run(sql, *values)`` inside one transaction.

    A serverless host keeps the rows beside the jobs, in the ledger's Postgres. A
    normal host has one disk and may have no database, so there it is a SQLite file.
    Times are epoch seconds and the SQL is the same on both.
    """
    if serverless.enabled():
        try:
            with ledger.connect() as conn:
                _bootstrap(ledger.schema_name(), conn.execute)
                conn.commit()
                yield lambda sql, *values: conn.execute(sql, values)
                conn.commit()
        except ledger.LedgerUnavailable:
            raise
        except Exception as exc:
            raise ledger.LedgerUnavailable() from exc
        return
    path = settings.data_dir() / "episodes.sqlite3"
    conn = sqlite3.connect(path, timeout=30, isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        _bootstrap(str(path), conn.execute)
        yield lambda sql, *values: conn.execute(sql.replace("%s", "?"), values)
        conn.execute("COMMIT")
    finally:
        conn.close()


def _bootstrap(key: str, execute: Callable[[str], Any]) -> None:
    with _LOCK:
        if key not in _READY:
            for table in _TABLES:
                execute(table)
            if serverless.enabled():  # a SQLite file can be deleted under a running process
                _READY.add(key)


def _create(episode_id: str, owner_id: str, doc: dict[str, Any]) -> None:
    with _transaction() as run:
        run(
            "INSERT INTO animind_core_episodes (id, owner, doc, created_at) VALUES (%s, %s, %s, %s)",
            episode_id, owner_id, _dump(doc), time.time(),
        )
        _add_part(run, episode_id, 0, PLAN, "queued")
        _add_part(run, episode_id, JOIN_N, JOIN, "waiting")


def _add_part(run: Callable[..., Any], episode_id: str, n: int, kind: str, status: str) -> None:
    run(
        "INSERT INTO animind_core_episode_parts (episode_id, n, kind, status, allowed) VALUES (%s, %s, %s, %s, %s)",
        episode_id, n, kind, status, TRIES,
    )


def _read(episode_id: str, owner_id: str | None = None) -> dict[str, Any] | None:
    """The episode with its parts. ``owner_id`` None is the worker, which has no user."""
    if not _ID.match(episode_id or ""):
        return None
    with _transaction() as run:
        row = run("SELECT owner, cancelled, doc FROM animind_core_episodes WHERE id = %s", episode_id).fetchone()
        if row is None or (owner_id is not None and row[0] != owner_id):
            return None
        parts = run(
            f"SELECT {', '.join(_COLUMNS)} FROM animind_core_episode_parts WHERE episode_id = %s ORDER BY n", episode_id,
        ).fetchall()
    rows = [dict(zip(_COLUMNS, part)) for part in parts]
    for part in rows:
        part["result"] = json.loads(part["result"]) if part["result"] else {}
    return {"id": episode_id, "owner": row[0], "cancelled": bool(row[1]), "parts": rows, **json.loads(row[2])}


def _claim(episode_id: str, n: int) -> int | None:
    """Take a queued part. The attempt number is the proof of holding it."""
    with _transaction() as run:
        row = run(
            """
            UPDATE animind_core_episode_parts
            SET status = 'running', attempts = attempts + 1, progress = 0, error = NULL, lease_until = %s
            WHERE episode_id = %s AND n = %s AND status = 'queued'
            RETURNING attempts
            """,
            time.time() + LEASE_S, episode_id, n,
        ).fetchone()
    return None if row is None else int(row[0])


class _Hold:
    """A claimed part. Calling it reports progress, renews the lease and notices a cancel."""

    def __init__(self, episode_id: str, n: int, attempt: int) -> None:
        self.episode_id, self.n, self.attempt = episode_id, n, attempt
        self._last = time.monotonic()

    def __call__(self, progress: float, result: dict[str, Any] | None = None) -> None:
        if result is None and time.monotonic() - self._last < BEAT_S:
            return
        self._last = time.monotonic()
        self._write("status = 'running', progress = %s, lease_until = %s", (progress, time.time() + LEASE_S), result)

    def finish(self, result: dict[str, Any], chapters: int = 0) -> None:
        """Done. A finished plan adds its chapters in the same transaction."""
        self._write("status = 'done', progress = 1, error = NULL", (), result, chapters)

    def fail(self, error: str) -> None:
        self._write(
            "status = CASE WHEN attempts >= allowed THEN 'failed' ELSE 'queued' END, "
            "error = %s, dispatches = 0, dispatched_at = NULL", (error,), None,
        )

    def _write(self, change: str, values: tuple, result: dict[str, Any] | None, chapters: int = 0) -> None:
        if result is not None:
            change, values = f"{change}, result = %s", (*values, _dump(result))
        with _transaction() as run:
            held = run(
                f"UPDATE animind_core_episode_parts SET {change} "
                "WHERE episode_id = %s AND n = %s AND status = 'running' AND attempts = %s RETURNING n",
                *values, self.episode_id, self.n, self.attempt,
            ).fetchone()
            for n in range(1, chapters + 1 if held else 0):
                _add_part(run, self.episode_id, n, CHAPTER, "queued")
        if held is None:
            raise Stopped("the part is no longer held by this worker")


def _settle(run: Callable[..., Any], episode_id: str) -> None:
    """Give up on dead workers, and open the join when every other part is done."""
    now = time.time()
    run(
        """
        UPDATE animind_core_episode_parts
        SET status = CASE WHEN attempts >= allowed THEN 'failed' ELSE 'queued' END,
            error = 'the worker stopped before it finished', dispatches = 0, dispatched_at = NULL
        WHERE episode_id = %s AND status = 'running' AND lease_until < %s
        """,
        episode_id, now,
    )
    run(
        """
        UPDATE animind_core_episode_parts SET status = 'failed', error = 'no worker accepted the work'
        WHERE episode_id = %s AND status = 'queued' AND dispatches >= %s AND dispatched_at < %s
        """,
        episode_id, serverless.MAX_DISPATCHES, now - serverless.REDISPATCH_S,
    )
    run(
        """
        UPDATE animind_core_episode_parts SET status = 'queued'
        WHERE episode_id = %s AND n = %s AND status = 'waiting' AND NOT EXISTS (
          SELECT 1 FROM animind_core_episode_parts AS earlier
          WHERE earlier.episode_id = %s AND earlier.n < %s AND earlier.status <> 'done'
        )
        """,
        episode_id, JOIN_N, episode_id, JOIN_N,
    )


def _next_offers(run: Callable[..., Any], episode_id: str) -> list[int]:
    """Queued parts to hand to a worker now, marked as offered."""
    now = time.time()
    fresh = now - serverless.REDISPATCH_S
    room = PARALLEL if serverless.enabled() else 1
    busy = run(
        "SELECT count(*) FROM animind_core_episode_parts WHERE episode_id = %s "
        "AND (status = 'running' OR (status = 'queued' AND dispatched_at >= %s))", episode_id, fresh,
    ).fetchone()[0]
    waiting = run(
        "SELECT n FROM animind_core_episode_parts WHERE episode_id = %s AND status = 'queued' "
        "AND (dispatched_at IS NULL OR dispatched_at < %s) ORDER BY n", episode_id, fresh,
    ).fetchall()
    return [n for (n,) in waiting[: max(0, room - busy)] if run(
        "UPDATE animind_core_episode_parts SET dispatches = dispatches + 1, dispatched_at = %s "
        "WHERE episode_id = %s AND n = %s AND status = 'queued' "
        "AND (dispatched_at IS NULL OR dispatched_at < %s) RETURNING n", now, episode_id, n, fresh,
    ).fetchone()]


def _dump(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False)


# ---------------------------------------------------------------- the episode, as a caller sees it

def submit(body: dict[str, Any], owner_id: str, base_url: str) -> dict[str, Any]:
    """Store an episode and offer its first part. Raises ``ValueError`` for a request that cannot work."""
    frame = current()
    if frame is None:
        raise RuntimeError("an episode needs a spend frame")
    if frame.block == "ledger":
        raise SpendDenied("ledger")
    request = _accept(body, owner_id)
    _within_cap(request["duration"])
    if not request["script"] and (frame.block or not _writer_configured()):
        raise WriterUnavailable()
    episode_id = uuid.uuid4().hex[:12]
    frame.job_id = episode_id
    _create(episode_id, owner_id, {"request": request, "baseUrl": base_url, "frame": pack_frame(frame)})
    return get(episode_id, owner_id) or {}


def _within_cap(seconds: float) -> None:
    """The operator's ``ANIMIND_SPEND_MAX_VIDEO_SEC``, applied to the whole episode."""
    frame = current()
    if frame is not None and frame.limits is not None and seconds > frame.limits.max_video_seconds:
        raise SpendDenied("over_cap")


def get(episode_id: str, owner_id: str) -> dict[str, Any] | None:
    """The owner's episode. A poll also offers work that no worker took."""
    if _read(episode_id, owner_id) is None:
        return None
    advance(episode_id)
    episode = _read(episode_id, owner_id)
    return None if episode is None else _public(episode)


def cancel(episode_id: str, owner_id: str) -> dict[str, Any] | None:
    """Stop the parts that are left. A running one notices within seconds. A finished episode stays."""
    if _read(episode_id, owner_id) is None:
        return None
    with _transaction() as run:
        stopped = run(
            "UPDATE animind_core_episode_parts SET status = 'cancelled' WHERE episode_id = %s AND status <> 'done' "
            "RETURNING n", episode_id,
        ).fetchall()
        if stopped:
            run("UPDATE animind_core_episodes SET cancelled = 1 WHERE id = %s", episode_id)
    return get(episode_id, owner_id)


def retry(episode_id: str, owner_id: str) -> dict[str, Any] | None:
    """Queue the failed parts again. Finished chapters keep their files."""
    if _read(episode_id, owner_id) is None:
        return None
    with _transaction() as run:
        run(
            "UPDATE animind_core_episode_parts SET status = 'queued', allowed = attempts + %s, error = NULL, "
            "dispatches = 0, dispatched_at = NULL WHERE episode_id = %s AND status = 'failed'", TRIES, episode_id,
        )
    return get(episode_id, owner_id)


def _public(episode: dict[str, Any]) -> dict[str, Any]:
    parts, request = episode["parts"], episode["request"]
    plan, rendered, joined = parts[0], parts[1:-1], parts[-1]
    planned = plan["result"].get("chapters") or []
    root = f"{episode['baseUrl']}/v1/files/{owner.job_rel(episode['owner'], episode['id'])}"
    status = _status(episode)
    chapters, start_ms, known = [], 0, True
    for index, part in enumerate(rendered):
        row = {"index": index + 1, "status": part["status"], "progress": round(part["progress"], 3),
               "attempts": part["attempts"], **{key: planned[index][key] for key in ("title", "scenario", "camera")}}
        if part["error"]:
            row["error"] = part["error"]
        if part["status"] == "done":
            row |= {"durationMs": part["result"]["durationMs"], "lines": part["result"]["lines"],
                    "videoUrl": f"{root}/{part['result']['folder']}/preview.mp4"}
            if known:
                row["startMs"] = start_ms
            start_ms += part["result"]["durationMs"]
        else:
            known = False
        chapters.append(row)
    progress = (
        WEIGHT[PLAN] * plan["progress"]
        + WEIGHT[CHAPTER] * sum(part["progress"] for part in rendered) / max(1, len(rendered))
        + WEIGHT[JOIN] * joined["progress"]
    )
    warnings = [*plan["result"].get("warnings", [])]
    for index, part in enumerate(rendered):
        warnings += [f"chapter {index + 1}: {note}" for note in part["result"].get("warnings", [])]
    out = {
        "id": episode["id"], "status": status, "progress": 1.0 if status == "done" else round(min(progress, 0.99), 3),
        "stage": next((part["kind"] for part in parts if part["status"] != "done"), JOIN),
        "topic": request["topic"], "targetDurationMs": round((plan["result"].get("durationS") or request["duration"]) * 1000),
        "chapters": chapters, "warnings": warnings,
        "usage": contract.publish(contract.from_rows(
            ledger.rows_for_job(ref_hash(episode["id"]) or ""), request_id=episode["frame"]["request_id"],
            user_ref=episode["owner"], job_id=episode["id"],
        ), job_id=episode["id"]),
    }
    if plan["status"] == "done":
        out |= {"voice": plan["result"]["voice"], "writer": plan["result"]["writer"]}
    if status == "failed":
        out["error"] = next((part["error"] for part in parts if part["status"] == "failed"), None)
    if status == "done":
        final = joined["result"]
        out["result"] = {key: value for key, value in final.items() if key != "file"} | {
            "videoUrl": f"{root}/{final['file']}",
        }
    return out


def _status(episode: dict[str, Any]) -> str:
    states = [part["status"] for part in episode["parts"]]
    if episode["cancelled"]:
        return "cancelled"
    if states[-1] == "done":
        return "done"
    if "running" in states or "queued" in states:
        return "queued" if states[0] == "queued" and not episode["parts"][0]["attempts"] else "running"
    return "failed" if "failed" in states else "running"


# ---------------------------------------------------------------- request

def _accept(body: dict[str, Any], owner_id: str) -> dict[str, Any]:
    """The request as the workers will read it."""
    cast = body.get("characters")
    if not isinstance(cast, list) or len(cast) != 1 or not isinstance(cast[0], dict):
        raise ValueError("a long episode is a monologue: send exactly one character")
    if str(body.get("template") or "solo").lower() not in {"solo", "monologue", "monólogo", "monologo"}:
        raise ValueError("a long episode is a monologue")
    scenario = body.get("scenario")
    if scenario is not None and scenario not in scene.SCENARIOS:
        raise ValueError(f"scenario must be one of {', '.join(scene.SCENARIOS)}")
    lang = languages.requested(body)
    topic = " ".join(str(body.get("topic") or "").split())[:200]
    if not topic:
        raise ValueError("topic is required")
    text = body.get("script")
    if text is not None and (not isinstance(text, str) or not text.strip()):
        raise ValueError("script must be the text to speak")
    if text and len(text) > MAX_SCRIPT_CHARS:
        raise ValueError(f"script is over {MAX_SCRIPT_CHARS} characters")
    if text:
        seconds = _script_seconds(split_script(text, chapter_seconds(), FASTEST_WORDS_PER_S), FASTEST_WORDS_PER_S)
    else:
        seconds = body.get("duration", 300)
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not MIN_S <= seconds <= MAX_S:
            raise ValueError(f"duration must be {MIN_S:.0f} to {MAX_S:.0f} seconds")
    return {
        "character": cast[0], "topic": topic, "language": lang, "duration": float(seconds),
        "script": text, "scenario": scenario, "format": "9:16" if body.get("format") == "9:16" else "16:9",
        "style": styles.pick(body.get("style") or cast[0].get("artStyle")),
        "tone": styles.pick_tone(body.get("tone") or "educacional"),
        "objective": styles.pick_objective(body.get("objective") or "ensinar"),
        "voices": body["voices"][:1] if isinstance(body.get("voices"), list) else None,
        "music": _accept_music(body.get("music"), owner_id),
    }


def _accept_music(music: Any, owner_id: str) -> str | None:
    """``calm`` is the synthesized bed, an id is a file this owner uploaded, and nothing is no music."""
    if music in (None, False):
        return None
    if music in (True, "calm"):
        return "calm"
    if isinstance(music, str) and _ID.match(music) and objects.restore(_music_file(owner_id, music)):
        return music
    raise ValueError("music must be \"calm\" or the id of a file you uploaded")


def _music_file(owner_id: str, music_id: str) -> Path:
    return settings.data_dir() / "users" / owner_id / "music" / f"{music_id}.m4a"


def keep_music(body: bytes, owner_id: str) -> dict[str, Any]:
    """Store a caller's audio file for their own episodes."""
    music_id = uuid.uuid4().hex[:12]
    target = _music_file(owner_id, music_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    source = target.with_suffix(".upload")
    try:
        source.write_bytes(body)
        soundtrack.import_audio(source, target)
    except ValueError:
        target.unlink(missing_ok=True)
        raise
    finally:
        source.unlink(missing_ok=True)
    objects.push_file(target)
    return {"id": music_id}


def _writer_configured() -> bool:
    return settings.script_llm_available() or (
        not settings.force_mock() and llm_providers.OpenRouterProvider().available()
    )


def chapter_seconds() -> float:
    return CHAPTER_FILL * min(CHAPTER_CAP_S, serverless.max_duration_s() or CHAPTER_CAP_S)


# ---------------------------------------------------------------- sentences and chapters

_BREAK = re.compile(
    r"(?:(?<=[.!?…])|(?<=[.!?…][\"”’)]))(?<!\b[A-Z]\.)(?<!\b(?:Dr|Sr|Mr|Ms|St|vs)\.)(?<!\b(?:Mrs|Sra)\.)(?<!\bProf\.)"
    r"\s+(?![a-zà-ÿ])|(?<=[。！？])"
)
_GREETING = re.compile(
    r"^(?:hello|hi|hey|welcome|good (?:morning|afternoon|evening)|my name is|today (?:we|i)(?:'ll| will| are| am)|"
    r"ol[áa]|oi|bem-?vind\w+|bo[am] (?:dia|tarde|noite)|meu nome é|hoje (?:vamos|vou|eu vou)|"
    r"in (?:the|our) (?:last|previous) chapter|no (?:último |capítulo )?(?:capítulo )?anterior)\b", re.I,
)
_FAREWELL = re.compile(
    r"\b(?:in conclusion|to conclude|to sum up|in summary|thank(?:s| you) for (?:watching|listening|your)|goodbye|"
    r"see you (?:soon|later|next|again|tomorrow)|em conclus[ãa]o|para concluir|em resumo|obrigad[oa] por|"
    r"at[ée] (?:a pr[óo]xima|logo|mais[.!]))|^(?:concluindo|resumindo)\b", re.I,
)


def split_sentences(text: str) -> list[str]:
    return [part for piece in _BREAK.split(text) if (part := " ".join((piece or "").split()))]


def _spoken_words(text: str) -> float:
    """Words, or an equivalent count for scripts written without spaces."""
    dense = len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", text))
    return scripts.words(text) + dense / 2


def _line_seconds(text: str, words_per_s: float) -> float:
    return _spoken_words(text) / words_per_s + _pause(text)


def _script_seconds(chapters: list[list[str]], words_per_s: float) -> float:
    seconds = titles.TITLE_S + titles.END_S + sum(_line_seconds(line, words_per_s) for lines in chapters for line in lines)
    if seconds > MAX_S * 1.05:
        raise ValueError(f"the script takes about {seconds / 60:.0f} minutes to say; the limit is {MAX_S / 60:.0f}")
    return min(seconds, MAX_S)


def _pause(text: str) -> float:
    return 0.45 if text[-1:] in "?…" else 0.3


def split_script(text: str, limit_s: float, words_per_s: float) -> list[list[str]]:
    """The caller's own text as chapters of whole sentences, of about equal length in this voice."""
    lines: list[str] = []
    for sentence in split_sentences(scripts._unquoted(text)):
        if lines and scripts.words(lines[-1]) < 6 and scripts.words(lines[-1]) + scripts.words(sentence) <= 18:
            lines[-1] += f" {sentence}"
        else:
            lines.append(sentence)
    seconds = [_line_seconds(line, words_per_s) for line in lines]
    if any(length > limit_s for length in seconds):
        raise ValueError("a sentence in the script is longer than a whole chapter")
    share = sum(seconds) / max(1, math.ceil(sum(seconds) / limit_s))
    chapters: list[list[str]] = []
    at, room = 0.0, 0.0
    for line, length in zip(lines, seconds):
        # A line belongs to the chapter its middle falls in, so lengths stay even without cutting it.
        if not chapters or (at + length / 2 >= share * len(chapters)) or room + length > limit_s * 1.1:
            chapters.append([])
            room = 0.0
        chapters[-1].append(line)
        at, room = at + length, room + length
    return chapters


def _direction(index: int, count: int) -> tuple[str, str]:
    """Scenario and camera when nobody chose them: a few long stays, with the camera changing at each chapter."""
    place = scene.SCENARIOS[index * len(scene.SCENARIOS) // max(count, len(scene.SCENARIOS))]
    return place, "wide" if index == count - 1 else CAMERAS[index % len(CAMERAS)]


# ---------------------------------------------------------------- part 0: the plan

def write_plan(request: dict[str, Any], attempt: int, kept: dict[str, Any],
               keep: Callable[[float, dict[str, Any]], None], work: Path) -> dict[str, Any]:
    """Voice, script, scenario and camera for the whole episode, decided once.

    ``kept`` is what an earlier attempt already paid for. ``keep`` stores each answer as it arrives.
    """
    lang, name = request["language"], personas.persona_name(str(request["character"].get("name") or ""))
    voice, warnings = kept.get("voice"), list(kept.get("voiceNotes") or [])
    if voice is None:
        # A voice that is down is replaced here, before anything is spoken. After this the episode keeps it.
        cast = casting.cast([request["character"]], lang, request["voices"])
        _words_per_s, warnings = render._probe_voices(cast, lang, work, set())
        voice = cast[0]
        kept = {**kept, "voice": voice, "voiceNotes": warnings}
    if request["script"]:
        pace = _pace(request["script"], voice, work)
        spoken = split_script(request["script"], chapter_seconds(), pace)
        seconds = _script_seconds(spoken, pace)
        _within_cap(seconds)
        chapters = [{"title": "", "lines": [{"text": text} for text in lines]} for lines in spoken]
    else:
        seconds = request["duration"]
        chapters, short = _write_script(request, name, voice, attempt, kept, keep, work)
        warnings = [*warnings, *short]
    count = len(chapters)
    for index, chapter in enumerate(chapters):
        place, camera = _direction(index, count)
        chapter["scenario"] = request["scenario"] or chapter.get("scenario") or place
        chapter["camera"] = chapter.get("camera") or camera
        for position, line in enumerate(chapter["lines"]):
            line["beat"] = (
                "gancho" if (index, position) == (0, 0)
                else "fechamento" if index == count - 1 and position == len(chapter["lines"]) - 1 else "argumento"
            )
            line["emotion"] = scripts.emotion_of(line, "argumento" if line["beat"] == "fechamento" else line["beat"])
            line["pauseAfterS"] = _pause(line["text"])
    return {"voice": voice, "chapters": chapters, "writer": "caller" if request["script"] else "llm",
            "durationS": seconds, "warnings": warnings}


def _pace(text: str, voice: dict[str, Any], work: Path) -> float:
    """Words per second of this voice in this language. Edge voices range from 2.7 to 4."""
    sample = " ".join(text.split()[:30])
    pcm, _rate = _voice(sample, voice, work / "pace.mp3", work / "pace.wav")
    return max(0.4, _spoken_words(sample) / max(0.3, len(pcm) / render.SAMPLE_RATE))


def _write_script(request: dict[str, Any], name: str, voice: dict[str, Any], attempt: int,
                  kept: dict[str, Any], keep: Callable[[float, dict[str, Any]], None], work: Path,
                  ) -> tuple[list[dict[str, Any]], list[str]]:
    lang = languages.profile(request["language"]).script
    count = max(2, math.ceil(request["duration"] / chapter_seconds()))
    again = f"\n(attempt {attempt})" if attempt > 1 else ""  # the ledger refuses to pay twice for one prompt
    state = {"voice": voice, "voiceNotes": kept.get("voiceNotes") or [], "outline": kept.get("outline"), "written": dict(kept.get("written") or {}),
             "reservedCents": kept.get("reservedCents", 0)}
    frame = current()
    if frame is not None:
        # One episode has one request budget, however many attempts its plan takes.
        frame.request_reserved_cents = max(frame.request_reserved_cents, state["reservedCents"])

    def ask(prompt: str) -> list[dict[str, Any]]:
        rows = scripts._ask_writer(prompt + again, allow_unavailable_gemini=False, kind="longform")
        if frame is not None:
            state["reservedCents"] = frame.request_reserved_cents
        return rows

    if not state["outline"]:
        state["outline"] = _outline(ask(_outline_prompt(request, name, lang, count)), count)
        keep(0.2, state)
    outline = state["outline"]

    pace = _pace(" ".join(row["idea"] for row in outline), voice, work)
    per_chapter = request["duration"] / count - LEAD_S - TAIL_S
    # A line of about 13 words is followed by a pause, so pauses take their share of the time.
    target = max(20, round(per_chapter / (1 / pace + 0.33 / 13)))

    sheet = _sheet(name, lang)
    warnings: list[str] = []
    batch = 6
    for first in range(0, count, batch):
        numbers = [n for n in range(first + 1, min(count, first + batch) + 1) if str(n) not in state["written"]]
        if not numbers:
            continue
        for tries in range(2):
            before = state["written"].get(str(numbers[0] - 1)) or []
            rows = ask(_chapters_prompt(request, name, lang, outline, numbers, target, before, shorter=bool(tries)))
            for n in numbers:
                fresh = _clean([row for row in rows if _number(row) == n], n, count, state["written"], sheet, name,
                               request["topic"], target)
                if _length(fresh) > _length(state["written"].get(str(n)) or []):
                    state["written"][str(n)] = fresh
            numbers = [n for n in numbers if _length(state["written"].get(str(n)) or []) < 0.6 * target]
            if not numbers:
                break
        for n in numbers:
            if _length(state["written"].get(str(n)) or []) < 0.35 * target:
                state["written"].pop(str(n), None)
                keep(0.2, state)
                raise RuntimeError(f"the script writer did not deliver chapter {n}")
            warnings.append(f"chapter {n} is shorter than planned")
        keep(0.2 + 0.75 * min(count, first + batch) / count, state)
    return [{**row, "lines": state["written"][str(n + 1)]} for n, row in enumerate(outline)], warnings


def _number(row: dict[str, Any]) -> int:
    try:
        return int(row.get("i"))
    except (TypeError, ValueError):
        return 0


def _length(lines: list[dict[str, Any]]) -> float:
    return sum(_spoken_words(line["text"]) for line in lines)


def _sheet(name: str, lang: str) -> dict[str, Any]:
    try:
        return personas.load(name, lang, fetch=settings.personas_online())
    except Exception:  # noqa: BLE001 — the sheet only guards against unmarked quotes
        _LOG.warning("no quote sheet for %s", name)
        return {}


def _outline(rows: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """``title | idea | open question | scenario | camera`` per chapter."""
    found: dict[int, dict[str, Any]] = {}
    for row in rows:
        cells = [scripts._unquoted(cell) for cell in str(row.get("text") or "").split("|")]
        if len(cells) < 3 or not cells[0] or not cells[1]:
            continue
        cells += [""] * (5 - len(cells))
        found.setdefault(_number(row), {
            "title": cells[0][:60], "idea": cells[1][:300], "question": cells[2][:300],
            "scenario": cells[3].lower() if cells[3].lower() in scene.SCENARIOS else None,
            "camera": cells[4].lower() if cells[4].lower() in CAMERAS else None,
        })
    if any(n not in found for n in range(1, count + 1)):
        raise RuntimeError("the script writer did not deliver a complete plan")
    return [found[n] for n in range(1, count + 1)]


def _clean(rows: list[dict[str, Any]], n: int, count: int, written: dict[str, list], sheet: dict[str, Any],
           name: str, topic: str, target: int) -> list[dict[str, Any]]:
    """Whole sentences only, said once in the episode, without a second hello or an early goodbye."""
    said = {personas.fold(line["text"]) for key, lines in written.items() if key != str(n) for line in lines}
    lines: list[dict[str, Any]] = []
    for row in rows:
        kept = []
        for sentence in split_sentences(scripts.tidy(scripts._unquoted(str(row.get("text") or "")))):
            key = personas.fold(sentence)
            if key in said or (n > 1 and _GREETING.search(sentence)) or (n < count and _FAREWELL.search(sentence)):
                continue
            said.add(key)
            kept.append(sentence)
        text = " ".join(kept)
        line = {"speaker": 0, "kind": "paraphrase", "text": text}
        if text and not scripts.check([line], [sheet], topic, [name]):
            lines.append({"text": text, "emotion": row.get("emotion")})
    while len(lines) > 2 and _length(lines) > 1.15 * target:
        lines.pop(-2 if n == count else -1)  # the episode keeps its last word
    return lines


def _outline_prompt(request: dict[str, Any], name: str, lang: str, count: int) -> str:
    places = f'always "{request["scenario"]}"' if request["scenario"] else f"one of {', '.join(scene.SCENARIOS)}"
    return f"""You plan one continuous {request['duration'] / 60:g}-minute monologue in {lang}, spoken by {name}, about: {request['topic']}
Tone: {styles.TONES[request['tone']]['prompt']}. Objective: {request['objective']}.
It is filmed as {count} chapters that play back to back as one video. Plan all {count} now.

Rules:
- Chapter 1 opens with a hook. Only chapter {count} concludes.
- Every chapter teaches one new idea that needs the chapter before it, and answers the question that chapter left open.
- Go from the everyday to the difficult, with a concrete scene or thought experiment in each chapter. No idea appears twice.
- Only facts that are established. No invented events, numbers or quotes.
- No chapter greets, introduces the speaker, recaps or says goodbye.

One entry per chapter: i is the chapter number (1 to {count}); text is exactly five cells separated by " | ":
title of 2 to 5 words | the idea, one sentence | the question it leaves open, one sentence | scenario | camera
Title, idea and question are in {lang}. Scenario is {places}. Camera is one of {', '.join(CAMERAS)}
(steady: explaining; close: intimate or surprising; wide: a change of place or a conclusion; build: tension that grows).

Answer JSON only: {{"lines": [{{"i": 1, "text": "... | ... | ... | ... | ...", "words": 0}}, ...]}}"""


def _chapters_prompt(request: dict[str, Any], name: str, lang: str, outline: list[dict[str, Any]], numbers: list[int],
                     target: int, before: list[dict[str, Any]], *, shorter: bool) -> str:
    count = len(outline)
    plan = "\n".join(f"  {n}. {row['title']}: {row['idea']} Leaves open: {row['question']}" for n, row in enumerate(outline, 1))
    so_far = " ".join(line["text"] for line in before[-3:])
    wanted = ", ".join(map(str, numbers))
    return f"""You write one continuous monologue in {lang}, spoken by {name}, about: {request['topic']}
Tone: {styles.TONES[request['tone']]['prompt']}. Objective: {request['objective']}.
The whole plan:
{plan}

Write only these chapters now: {wanted}.
{f'The viewer has just heard: {so_far}' if so_far else 'The first line is the hook: a question or a striking claim of at most 14 words.'}

Rules:
- About {target} words per chapter ({round(target * 0.9)} to {round(target * 1.1)}), in {max(3, round(target / 13))} or so lines.
  {'The last draft was too short. Reach the word count.' if shorter else 'Count them.'}
- One line is one or two complete sentences, 8 to 20 words, easy to say aloud. Every chapter ends on a complete sentence.
- Continue in mid-thought from chapter to chapter. No greeting, no introduction, no recap, no "in this chapter".
- Only chapter {count} concludes. It ends on one memorable sentence and does not thank anyone.
- First person, in the character's ideas. Never present a line as a real quote: no quotation marks, no "as I wrote".
- Only established facts. Never repeat a sentence or an example.
- No stage directions, headings, lists, emoji or symbols that cannot be spoken.
- emotion is one of: {', '.join(scripts.EMOTIONS)}.

Answer JSON only, in order, one entry per line, where i is the chapter number:
{{"lines": [{{"i": {numbers[0]}, "text": "...", "words": 0, "emotion": "neutro"}}, ...]}}"""


# ---------------------------------------------------------------- parts 1..n: one chapter

class _ChapterScene(scene.Scene):
    """The normal scene, with the chapter's camera intent applied to each line's shot."""

    def __init__(self, *, camera: str, card: bool, **kwargs: Any) -> None:
        self.intent, self.card = camera, card
        super().__init__(**kwargs)

    def _lower_third(self, idx: int) -> Image.Image:
        return super()._lower_third(idx) if self.card else Image.new("RGBA", (1, 1))

    def shot_for(self, speaker: int, i: int) -> scene.Shot:
        shot = super().shot_for(speaker, i)
        if speaker < 0 or self.intent == "steady" or shot.kind == "wide":
            return shot
        if self.intent == "wide":
            return shot if self.vertical or i % 2 else scene.Shot(scene.W / 2, scene.H * 0.5, 1.0, "wide")
        near = self._mouth_above_captions(self._shot_for(speaker, i, True, False), speaker)
        if self.intent == "build":  # from the usual framing into the close-up, line by line
            u = i / max(1, len(self.script) - 1)
            near = scene.Shot(
                shot.cx + (near.cx - shot.cx) * u, shot.cy + (near.cy - shot.cy) * u,
                shot.zoom + (near.zoom - shot.zoom) * u, near.kind if u > 0.5 else shot.kind,
            )
        return self._keep_head_in_frame(near, speaker)


def render_chapter(request: dict[str, Any], plan: dict[str, Any], index: int, owner_id: str, work: Path,
                   beat: Callable[[float], None]) -> dict[str, Any]:
    """One chapter as ``preview.mp4`` and ``voice.wav`` in ``work``, through the normal render's own steps.

    Every line uses the planned voice at its planned pitch and rate. A long line is not sped up.
    """
    from animation.parametric.renderer import AnimationRenderer  # noqa: PLC0415

    began = time.perf_counter()
    chapter, last = plan["chapters"][index], index == len(plan["chapters"]) - 1
    character, lang, fmt = request["character"], request["language"], request["format"]
    language = languages.profile(lang)
    skin = characters.find_skin(str(character.get("id") or ""), owner_id)
    # The scene fades at its own ends. Inside the episode those frames are rendered for no one: the
    # picture starts after the fade-in and stops before the fade-out, so a seam is a plain cut.
    skipped = 0.0 if index == 0 else scene.FADE_IN_S
    unseen = 0.0 if last else scene.FADE_OUT_S
    lead = titles.TITLE_S if index == 0 else LEAD_S
    tail = titles.END_S if last else TAIL_S

    lines, sources, pieces, t = [], set(), [_silence(lead)], lead
    available = None if skin is None else tuple(
        view for view in ("front", "left", "right") if (skin / "views" / view / "view.json").is_file()
    )
    for i, planned in enumerate(chapter["lines"]):
        clip = work / f"line_{i}.wav"
        pcm, rate = _voice(planned["text"], plan["voice"], work / f"line_{i}.mp3", clip)
        seconds = len(pcm) / render.SAMPLE_RATE
        cues, source = render.line_visemes(clip, planned["text"], skipped + t, language.rhubarb)
        sources.add(source)
        lines.append({
            **planned, "speaker": 0, "kind": "paraphrase", "visemes": cues, "ttsRate": rate,
            "startMs": int((skipped + t) * 1000), "endMs": int((skipped + t + seconds) * 1000),
            "view": render.line_view("solo", 0, i, planned["beat"], available=available),
        })
        pause = 0.0 if i == len(chapter["lines"]) - 1 else planned["pauseAfterS"]
        pieces += [pcm, _silence(pause)]
        t += seconds + pause
        beat(0.05 + 0.2 * (i + 1) / len(chapter["lines"]))
    track = np.concatenate([*pieces, _silence(tail)])
    per_frame = render.SAMPLE_RATE // scene.FPS
    frames = math.ceil(len(track) / per_frame)
    track = np.pad(track, (0, frames * per_frame - len(track)))  # whole frames: the join has nothing to round
    render._write_pcm(work / "voice.wav", track)
    seconds = frames / scene.FPS

    warnings: list[str] = []
    limit = serverless.max_duration_s()
    if limit is not None and seconds > limit:
        warnings.append(f"{seconds:.0f}s is over this host's {limit:g}s per render")
    if skin is not None and any(frameqa.preflight_happy(skin / "views" / view) for view in ("front", "left", "right")):
        warnings += render._repair_cast_mouths([skin])
    name = str(character.get("name") or "")
    disclaimer = {
        "pt-BR": render.PARODY_DISCLAIMER, "en-US": render.PARODY_DISCLAIMER_EN,
    }.get(language.script, "")

    def shoot() -> tuple[_ChapterScene, dict[str, Any]]:
        film = _ChapterScene(
            # The name card shows at the start of a scene. With a title under it, it marks the chapter;
            # without one it would only introduce the speaker again.
            camera=chapter["camera"], card=index == 0 or bool(chapter["title"]), template="solo", scenario=chapter["scenario"],
            rigs=[render._rig_views(skin, "solo", 0, chapter["scenario"])], script=lines,
            envelope=render.envelope(np.concatenate([_silence(skipped), track])), env_fps=render.ENV_FPS,
            duration_s=skipped + seconds + unseen, disclaimer=disclaimer, names=[name],
            roles=[chapter["title"] or render.role_line(character, "solo", request["topic"], lang)],
            lang=lang, fmt=fmt, style=request["style"], topic=request["topic"],
        )

        def pictures() -> Iterator[np.ndarray]:
            for k in range(frames):
                beat(0.25 + 0.65 * k / frames)
                yield np.asarray(film.frame(skipped + k / scene.FPS).convert("RGB"))

        with render._RENDER_LOCK:
            AnimationRenderer(width=film.OW, height=film.OH, fps=scene.FPS).render(
                frame_iter=pictures(), audio_path=work / "voice.wav", output_path=work / "preview.mp4",
                duration_s=seconds, preset="veryfast", crf=20, gop=48, tune="animation", threads=2,
                deterministic=True, encode_timeout_s=900, retain_frames=False,
            )
        return film, {
            "fps": scene.FPS, "size": [film.OW, film.OH], "frames": film.trace,
            "speech": [{"start": x["startMs"] / 1000, "end": x["endMs"] / 1000, "speaker": 0} for x in lines],
        }

    video = work / "preview.mp4"
    film, trace = shoot()
    report = frameqa.check(video, trace)
    spent = time.perf_counter() - began
    if not report["pass"] and (not serverless.enabled() or 2 * spent < 0.8 * serverless.INVOCATION_S):
        repaired = render._repair_cast_mouths([skin])
        if repaired:
            warnings += repaired
            film, trace = shoot()
            report = frameqa.check(video, trace)
    report = render.settle_frame_qa(video, report, repaired=warnings)
    beat(0.95)
    for file in ("preview.mp4", "voice.wav"):
        objects.push_file(work / file)
    telemetry.record(
        "render", latency_ms=(time.perf_counter() - began) * 1000, frame_qa=report, artifact=video,
        metadata={"template": "longform-chapter", "language": lang, "durationMs": round(seconds * 1000),
                  "test": bool(settings.force_mock())},
    )
    return {
        "folder": work.name, "durationMs": round(seconds * 1000), "width": film.OW, "height": film.OH,
        "visemeSource": sorted(sources), "rigged": skin is not None, "warnings": report.get("warnings") or [],
        "lines": [
            {"text": x["text"], "startMs": round(x["startMs"] - skipped * 1000), "endMs": round(x["endMs"] - skipped * 1000),
             "ttsRate": x["ttsRate"]} for x in lines
        ],
    }


def _voice(text: str, pick: dict[str, Any], mp3: Path, clip: Path) -> tuple[np.ndarray, str]:
    """One line at the voice's own pace. An episode makes some 200 of these calls, so a dropped one is repeated.

    A voice that stays down fails the chapter. A stand-in would change the speaker's voice halfway.
    """
    for wait in (2.0, 8.0, None):
        try:
            return render._voice_line(text, pick, mp3, clip, math.inf)
        except SpendDenied:
            raise
        except Exception as exc:  # noqa: BLE001 — edge-tts reports a dropped connection in several ways
            if wait is None:
                raise
            _LOG.warning("voice line failed (%s); trying again", type(exc).__name__)
            time.sleep(wait)
    raise AssertionError("unreachable")


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * render.SAMPLE_RATE), dtype=np.int16)


# ---------------------------------------------------------------- last part: the join

def join_chapters(episode: dict[str, Any], root: Path, beat: Callable[[float], None]) -> dict[str, Any]:
    music = episode["request"]["music"]
    clips = []
    for n, part in enumerate(episode["parts"][1:-1], 1):
        folder = root / part["result"]["folder"]
        for file in ("preview.mp4", "voice.wav"):
            if not objects.restore(folder / file):
                raise RuntimeError(f"chapter {n} is no longer stored")
        clips.append(soundtrack.Clip(folder / "preview.mp4", folder / "voice.wav"))
        beat(0.2 * n / (len(episode["parts"]) - 2))
    bed: Path | bool = music == "calm"
    if music and not bed:
        bed = _music_file(episode["owner"], music)
        if not objects.restore(bed):
            raise RuntimeError("the music file is no longer stored")
    out = root / "episode.mp4"
    report = soundtrack.join(clips, out, bed=bed, progress=lambda done: beat(0.2 + 0.7 * done))
    objects.push_file(out)
    return {
        "file": out.name, "durationMs": round(report["durationS"] * 1000), "width": report["width"],
        "height": report["height"], "loudnessLufs": report["lufs"], "music": music, "bytes": report["bytes"],
        "videoCopied": report["videoCopied"], "joinTiming": report["timing"],
    }


# ---------------------------------------------------------------- workers

def advance(episode_id: str) -> None:
    """Open what is ready and hand it to workers."""
    with _transaction() as run:
        _settle(run, episode_id)
        offers = _next_offers(run, episode_id)
        row = run("SELECT doc FROM animind_core_episodes WHERE id = %s", episode_id).fetchone() if offers else None
    base_url = json.loads(row[0])["baseUrl"] if row else ""
    for n in offers:
        if _dispatch(episode_id, n, base_url) == "busy":
            # A busy instance is not a refusal. It is asked again later without using up an offer.
            with _transaction() as run:
                run("UPDATE animind_core_episode_parts SET dispatches = dispatches - 1 "
                    "WHERE episode_id = %s AND n = %s AND status = 'queued' AND dispatches > 0", episode_id, n)


def _dispatch(episode_id: str, n: int, base_url: str) -> str:
    """Start one part: in its own request on a serverless host, else in a thread."""
    if not serverless.enabled():
        threading.Thread(target=run_part, args=(episode_id, n), daemon=True).start()
        return "accepted"
    return serverless.dispatch(f"{episode_id}/parts/{n}", base_url)


def run_part(episode_id: str, n: int) -> str:
    """Do one queued part now. ``busy`` leaves it queued, ``skipped`` means someone else has it."""
    shared = serverless.enabled()  # an instance has the CPU and memory for one render of either kind
    if shared and not render._WORKER.acquire(blocking=False):
        return "busy"
    try:
        attempt = _claim(episode_id, n) if _ID.match(episode_id or "") else None
        if attempt is None:
            return "skipped"
        hold = _Hold(episode_id, n, attempt)
        try:
            episode = _read(episode_id) or {}
            part = next(part for part in episode["parts"] if part["n"] == n)
            result = _work(episode, part, hold)
            hold.finish(result, len(result["chapters"]) if part["kind"] == PLAN else 0)
        except Stopped:
            return "stopped"
        except ledger.LedgerUnavailable:
            raise  # nothing can be recorded without the rows; the lease runs out and the part is offered again
        except Exception as exc:  # noqa: BLE001 — surfaced on the part
            _LOG.exception("episode %s part %d failed", episode_id, n)
            try:
                hold.fail(str(exc)[:300] or type(exc).__name__)
            except Stopped:
                return "stopped"
    finally:
        if shared:
            render._WORKER.release()
    advance(episode_id)
    return "ran"


def _work(episode: dict[str, Any], part: dict[str, Any], hold: _Hold) -> dict[str, Any]:
    request, owner_id = episode["request"], episode["owner"]
    root = settings.data_dir() / owner.job_rel(owner_id, episode["id"])
    # An attempt writes to its own folder, so a worker that lost its lease cannot touch the next one's files.
    label = f"chapter{part['n']:02d}" if part["kind"] == CHAPTER else part["kind"]
    work = root / f"{label}-{hold.attempt}"
    work.mkdir(parents=True, exist_ok=True)
    with frame_scope(reopen_frame(episode["frame"])), personas.user_scope(owner_id):
        if part["kind"] == PLAN:
            return write_plan(request, hold.attempt, part["result"], hold, work)
        if part["kind"] == CHAPTER:
            return render_chapter(request, episode["parts"][0]["result"], part["n"] - 1, owner_id, work, hold)
        return join_chapters(episode, root, hold)
