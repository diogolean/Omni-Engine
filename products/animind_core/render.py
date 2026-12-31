"""POST /v1/render + GET /v1/jobs/{id}.

Per line: edge-tts voice -> Rhubarb visemes (``animation.parametric.rhubarb``,
envelope fallback) with absolute times. The v2 rigs made by this core are
composited by :mod:`products.animind_core.scene` and encoded by the Rigly
renderer (``animation.parametric.renderer.AnimationRenderer``) into
``jobs/<id>/preview.mp4``. Characters the core did not make (photo rigs, mock
placeholders from the app) are drawn as a neutral silhouette.
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
import wave
from pathlib import Path
from typing import Any

import numpy as np

from . import (
    casting,
    characters,
    frameqa,
    job_rows,
    languages,
    objects,
    owner,
    personas,
    rig,
    scene,
    serverless,
    settings,
    styles,
    telemetry,
    titles,
)
from . import script as scripts

_LOG = logging.getLogger("animind_core")
PARODY_DISCLAIMER = "Paródia • Gerado por IA"
PARODY_DISCLAIMER_EN = "Parody • AI generated"
SAMPLE_RATE = 24000
GAP_S = 0.3
ENV_FPS = 100
_JOBS: dict[str, dict[str, Any]] = {}
_JOB_ID = re.compile(r"^[A-Za-z0-9_-]{8,80}$")
_LOCK = threading.Lock()
_RENDER_LOCK = threading.Lock()
_WORKER = threading.Lock()  # a serverless instance has the CPU and memory for one render


FAST_PCT = 15  # re-voice a line that overruns its beat budget (on top of the cast pace)
# The spoken timeline, measured after TTS, must land this close to the request.
MEASURED_TOLERANCE_S = 2.0


CAMERA_BEATS = ("gancho", "virada", "fechamento", "resumo", "síntese")


def line_view(
    template: str,
    speaker: int,
    index: int,
    beat: str = "",
    available: set[str] | tuple[str, ...] | None = None,
) -> str:
    """Hook, the debate's turn and closing lines address the camera (front view); otherwise debate speakers face
    each other and solo/lesson turn between front and a 3/4 view on every other line.

    When ``available`` is given, a missing wanted view falls back to another view that exists on the rig.
    """
    if beat in CAMERA_BEATS:
        wanted = "front"
    elif template in {"debate", "dialogue"}:
        wanted = "right" if speaker == 0 else "left"
    else:
        # Front, then one side, then front again. Odd lines alternate the two sides
        # so a solo can turn left and still come back to the camera.
        wanted = "front" if index % 2 == 0 else ("left" if index % 4 == 1 else "right")
    return _pick_view(wanted, available)


def _pick_view(wanted: str, available: set[str] | tuple[str, ...] | None) -> str:
    if not available:
        return wanted
    present = {name for name in available if name}
    if wanted in present:
        return wanted
    for name in ("front", "right", "left"):
        if name in present:
            return name
    return wanted


def role_line(char: dict[str, Any], template: str, topic: str, lang: str) -> str:
    """Lower-third second line: the photo's source when there is one, else the scene and topic."""
    attr = (char.get("photo") or {}).get("attribution") or {}
    profile = languages.profile(lang)
    if attr.get("author"):
        prefix = f"{profile.photo}: " if profile.photo else ""
        return f"{prefix}{attr['author']} · {attr.get('license', '')}".strip(" ·")
    if lang not in languages.PROFILES:
        return topic
    kind = "Debate" if template == "debate" else profile.lesson if template == "lesson" else profile.talk
    return f"{kind} · {topic}"


_TTS_DELAYS_S = (0.4, 1.2, 2.5)


def _tts_attempts() -> int:
    raw = (os.getenv("ANIMIND_TTS_ATTEMPTS") or "").strip()
    try:
        return max(1, int(raw)) if raw else 3
    except ValueError:
        return 3


def _tts_retryable(exc: BaseException) -> bool:
    """edge-tts ``NoAudioReceived`` is transient: the same call succeeds on a later try.

    ``ConnectionClosedBeforeAudio`` is not retried here. edge-tts already did, for about ten
    seconds, and the voice can stay down for minutes: see ``_voice_down``.
    """
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    return "noaudioreceived" in name or "incompleteaudio" in name or "no audio" in text or "noaudioreceived" in text


VOICE_SWAPS = 4  # voices given up per job; each costs about 10 s of edge-tts retries


class VoiceUnavailable(RuntimeError):
    """Edge answered with no voice this job could use."""


def _voice_down(exc: BaseException) -> bool:
    """Edge gave no usable audio in this voice. Matched by name so edge-tts stays a lazy import."""
    return bool({"NoAudioReceived", "IncompleteAudio"} & {cls.__name__ for cls in type(exc).__mro__})


def _recast(voices: list[dict[str, Any]], speaker: int, lang: str, down: set[str], exc: Exception) -> str:
    """Replace a speaker's dead voice in ``voices`` and return the note for the job's warnings."""
    lost = voices[speaker]
    down.add(lost["voice"])
    others = {pick["voice"] for i, pick in enumerate(voices) if i != speaker}
    spare = casting.understudy(lost, lang, down, others) if len(down) <= VOICE_SWAPS else None
    if spare is None:
        raise VoiceUnavailable(f"no Edge voice answered ({', '.join(sorted(down))}): {exc}") from exc
    voices[speaker] = spare
    _LOG.warning("edge-tts %s: %s replaced by %s", type(exc).__name__, lost["voice"], spare["voice"])
    return f"voice {lost['label']} is not answering; {spare['label']} was used instead"


def _probe_voices(voices: list[dict[str, Any]], lang: str, work: Path, down: set[str]) -> tuple[float, list[str]]:
    """Hear every cast voice once, replacing the ones that are down. Returns the first speaker's words per second.

    This runs before the script, so a voice outage cannot waste a paid text call.
    """
    text = "Keep the facts and leave room to daydream."
    notes: list[str] = []
    heard: dict[str, float] = {}
    for speaker in range(len(voices)):
        while voices[speaker]["voice"] not in heard:
            try:
                pcm, _rate = _voice_line(text, voices[speaker], work / "probe.mp3", work / "probe.wav", 8.0, 0)
            except Exception as exc:  # noqa: BLE001 — only a dead voice is replaced
                if not _voice_down(exc):
                    raise
                notes.append(_recast(voices, speaker, lang, down, exc))
                continue
            heard[voices[speaker]["voice"]] = len(pcm) / SAMPLE_RATE
    return scripts.measured_rate(text, heard[voices[0]["voice"]]), notes


def _failure_code(exc: BaseException) -> str:
    from .spend.guard import SpendDenied  # noqa: PLC0415

    if isinstance(exc, SpendDenied):
        return exc.block
    return "voice_unavailable" if isinstance(exc, VoiceUnavailable) or _voice_down(exc) else "render_failed"


async def _tts(text: str, voice: str, out: Path, rate: str = "+0%", pitch: str = "+0Hz") -> None:
    import edge_tts  # noqa: PLC0415

    from .spend.guard import admit_unpriced  # noqa: PLC0415

    attempts = _tts_attempts()
    last: BaseException | None = None
    for attempt in range(attempts):
        try:
            with admit_unpriced(provider="edge-tts", model=voice, operation="speech", attempt=attempt + 1):
                await edge_tts.Communicate(text, voice, rate=rate, pitch=pitch).save(str(out))
            return
        except Exception as exc:  # noqa: BLE001 — only the transient audio miss is retried
            last = exc
            if not _tts_retryable(exc) or attempt + 1 >= attempts:
                raise
            _LOG.warning("edge-tts %s on attempt %d/%d; retrying", type(exc).__name__, attempt + 1, attempts)
            await asyncio.sleep(_TTS_DELAYS_S[min(attempt, len(_TTS_DELAYS_S) - 1)])
    if last is not None:
        raise last


def _voice_line(text: str, pick: dict[str, Any], mp3: Path, clip: Path, max_s: float,
                rate_adj: int = 0) -> tuple[np.ndarray, str]:
    """edge-tts clip as PCM in the cast voice, nudged by the beat's ``rateAdj`` (quotes slower, jabs faster),
    with its dead air tightened (see ``tighten``); re-voiced faster once when it still overruns ``max_s``."""
    args = casting.edge_args(pick, rate_adj)
    pcm = _voice(text, pick["voice"], mp3, clip, args)
    if len(pcm) / SAMPLE_RATE > max_s:
        args = casting.edge_args(pick, max(rate_adj, 0) + FAST_PCT)
        pcm = _voice(text, pick["voice"], mp3, clip, args)
    return pcm, args["rate"]


def timeline_seconds(speech: list[float], lines: list[dict[str, Any]]) -> float:
    """Title card, measured speech, pauses, act gaps and the end card."""
    pauses = sum(float(line.get("pauseAfterS") or 0) for line in lines)
    gaps = 0.0
    for index in range(1, len(lines)):
        act = lines[index].get("act")
        if act and act != lines[index - 1].get("act"):
            gaps += titles.ACT_GAP_S
    return titles.TITLE_S + sum(speech) + pauses + gaps + titles.END_S


def _full_line(text: str) -> str:
    """A replacement is a finished sentence. A chopped word is not spoken."""
    text = " ".join(str(text or "").split())
    if len(text.split()) < 3 or text[-1:] not in ".?!…":
        return ""
    return text


def _middle_nonquote(lines: list[dict[str, Any]]) -> int | None:
    """Index of a paraphrase that is neither the opening nor the closing line."""
    choices = [
        i for i in range(1, len(lines) - 1)
        if lines[i].get("kind") != "quote"
    ]
    if not choices:
        return None
    return choices[len(choices) // 2]


def fit_measured_duration(
    lines: list[dict[str, Any]],
    speech: list[float],
    target: float,
    respeak,
    *,
    tolerance: float = MEASURED_TOLERANCE_S,
    rewrite=None,
) -> tuple[list[dict[str, Any]], list[float]]:
    """Land the measured timeline within ``tolerance`` of ``target``.

    ``respeak(text, line) -> seconds`` voices a whole line. ``rewrite(line, *, shorter, words)``
    may return a new complete sentence. Audio is never sliced, so a word cannot be cut in half.
    When a shorter sentence is not enough, a middle non-quote line is dropped and the rest
    stay as fully synthesized takes.
    """
    lines = [dict(line) for line in lines]
    speech = [float(item) for item in speech]
    if not lines:
        return lines, speech
    for _ in range(12):
        delta = timeline_seconds(speech, lines) - float(target)
        if abs(delta) <= tolerance:
            break
        if delta > tolerance:
            pause_cut = False
            for line in lines:
                pause = float(line.get("pauseAfterS") or 0)
                if pause > 0.05:
                    line["pauseAfterS"] = round(max(0.0, pause - min(pause, delta - tolerance)), 3)
                    pause_cut = True
                    break
            if pause_cut:
                continue
            rewritten = False
            if rewrite is not None:
                order = sorted(range(len(lines)), key=lambda i: speech[i], reverse=True)
                for index in order:
                    if lines[index].get("kind") == "quote":
                        continue
                    fresh = _full_line(rewrite(
                        lines[index], shorter=True, words=max(4, scripts.words(str(lines[index].get("text") or "")) // 2),
                    ))
                    if not fresh or fresh == lines[index].get("text"):
                        continue
                    lines[index]["text"] = fresh
                    speech[index] = float(respeak(fresh, lines[index]))
                    rewritten = True
                    break
            if rewritten:
                continue
            middle = _middle_nonquote(lines)
            if middle is None:
                break
            trial_lines = lines[:middle] + lines[middle + 1:]
            trial_speech = speech[:middle] + speech[middle + 1:]
            before = abs(delta)
            after = abs(timeline_seconds(trial_speech, trial_lines) - float(target))
            if after >= before:
                break
            lines, speech = trial_lines, trial_speech
            continue
        if rewrite is None:
            break
        last = lines[-1]
        fresh = _full_line(rewrite(last, shorter=False, words=scripts.words(str(last.get("text") or "")) + 6))
        if not fresh or fresh == last.get("text"):
            break
        last["text"] = fresh
        speech[-1] = float(respeak(fresh, last))
    return lines, speech


def _voice(text: str, voice: str, mp3: Path, clip: Path, args: dict[str, str]) -> np.ndarray:
    asyncio.run(_tts(text, voice, mp3, **args))
    _to_wav(mp3, clip)
    pcm = tighten(_read_pcm(clip))
    _write_pcm(clip, pcm)  # visemes are read from the clip, so it must match the tightened audio
    return pcm


SENTENCE_GAP_S = 0.38  # edge-tts leaves ~0.9 s after every "." / "?"; a spoken beat is ~0.3-0.4 s
EDGE_S = 0.06


def tighten(pcm: np.ndarray, gap_s: float = SENTENCE_GAP_S, edge_s: float = EDGE_S) -> np.ndarray:
    """Short multi-sentence lines ("Vontade? Bonita palavra. Agora defina.") sound slow with edge-tts' long
    sentence pauses: every silent run longer than ``gap_s`` is cut to ``gap_s`` and lead/tail silence to
    ``edge_s`` (the script's ``pauseAfterS`` sets the gap between lines). Cuts fall inside silence, so no clicks."""
    if len(pcm) == 0:
        return pcm
    hop = SAMPLE_RATE // 100
    n = len(pcm) // hop
    if n == 0:
        return pcm
    rms = np.sqrt(np.mean(pcm[: n * hop].astype(np.float64).reshape(n, hop) ** 2, axis=1))
    quiet = rms < max(120.0, 0.03 * float(rms.max()))
    keep = np.ones(n, dtype=bool)
    i = 0
    while i < n:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < n and quiet[j]:
            j += 1
        limit = int(round((edge_s if i == 0 or j == n else gap_s) * 100))
        if j - i > limit:
            if i == 0:
                keep[: j - limit] = False  # keep the silence right before speech
            elif j == n:
                keep[i + limit:] = False
            else:
                half = limit // 2
                keep[i + half: j - (limit - half)] = False
        i = j
    mask = np.repeat(keep, hop)
    return np.concatenate([pcm[: n * hop][mask], pcm[n * hop:] if keep[-1] else pcm[:0]])


def sync_line_takes(work: Path, pcms: list[np.ndarray]) -> None:
    """Write the final take over ``line_N.wav`` and delete leftover fit files.

    A rewritten debate line used to leave the first synthesis on disk, so the
    viseme pass and any later listen did not match the soundtrack.
    """
    keep = {f"line_{index}.wav" for index in range(len(pcms))}
    for index, pcm in enumerate(pcms):
        _write_pcm(work / f"line_{index}.wav", pcm)
    for path in list(work.glob("line_*.wav")) + list(work.glob("line_*.mp3")):
        if path.name not in keep:
            path.unlink()


def _write_pcm(path: Path, pcm: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.astype(np.int16).tobytes())


def _to_wav(src: Path, dst: Path) -> None:
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-ar", str(SAMPLE_RATE), "-ac", "1", "-sample_fmt", "s16", str(dst)],
                   check=True, timeout=120)


def _read_pcm(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def envelope(pcm: np.ndarray, fps: int = ENV_FPS) -> np.ndarray:
    """RMS per 1/fps s, normalised to 0..1."""
    hop = SAMPLE_RATE // fps
    n = max(1, int(np.ceil(len(pcm) / hop)))
    padded = np.zeros(n * hop, dtype=np.float32)
    padded[: len(pcm)] = pcm.astype(np.float32) / 32768.0
    env = np.sqrt((padded.reshape(n, hop) ** 2).mean(axis=1))
    return env / max(float(env.max()), 1e-6)


def line_visemes(clip: Path, text: str, offset_s: float, recognizer: str = "phonetic") -> tuple[list[dict[str, Any]], str]:
    """Rhubarb cues for one line, shifted to track time. Returns (cues, source)."""
    from animation.parametric import rhubarb  # noqa: PLC0415

    cues = rhubarb.analyze_visemes(
        clip, dialog_text=text, allow_download=False, recognizer=recognizer
    )
    source = "rhubarb"
    if not cues:
        cues = envelope_visemes(_read_pcm(clip))
        source = "envelope"
    return smooth_visemes([{"t": round(offset_s + float(t), 3), "v": str(v)} for t, v in cues]), source


# Envelope fallback (no Rhubarb binary): one mouth per syllable-sized window, not per 10 ms envelope
# step.  The shared ``rhubarb.visemes_from_envelope`` changes shape every envelope sample, so every
# cue is shorter than a video frame and ``smooth_visemes`` used to absorb them all into the first
# "X": a frozen mouth for the whole line.  Here a window's peak picks the openness band and voiced
# windows rotate through that band, so consecutive syllables never repeat the same mouth.
SYLLABLE_S = 0.09
SILENCE = 0.08
ENVELOPE_BANDS: tuple[tuple[float, tuple[str, ...]], ...] = (
    (0.28, ("B", "F", "B", "G")),
    (0.55, ("C", "B", "E", "G")),
    (1.01, ("D", "C", "E", "B")),
)


def envelope_visemes(pcm: np.ndarray, fps: int = ENV_FPS) -> list[tuple[float, str]]:
    env = envelope(pcm, fps) if len(pcm) else np.zeros(1)
    hop = max(1, round(SYLLABLE_S * fps))
    cues: list[tuple[float, str]] = []
    voiced = 0
    for w in range(int(np.ceil(len(env) / hop))):
        level = float(env[w * hop:(w + 1) * hop].max())
        if level < SILENCE:
            v = "X"
        else:
            shapes = next(sh for ceiling, sh in ENVELOPE_BANDS if level < ceiling)
            v = shapes[voiced % len(shapes)]
            if cues and cues[-1][1] == v:
                v = shapes[(voiced + 1) % len(shapes)]
            voiced += 1
        if not cues or cues[-1][1] != v:
            cues.append((round(w * hop / fps, 3), v))
    return cues or [(0.0, "X")]


# Short syllables do not get the full jaw: an "ah" (D) shorter than 80 ms is drawn as C, a 40 ms blip
# of any open shape as B, and a cue shorter than one frame is absorbed by its neighbour.
OPEN_STEP = {"D": "C", "E": "C", "C": "B", "F": "B", "H": "B"}


def smooth_visemes(cues: list[dict[str, Any]], frame_s: float = 1 / 24) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, c in enumerate(cues):
        dur = (cues[i + 1]["t"] - c["t"]) if i + 1 < len(cues) else 1.0
        v = c["v"]
        if v == "D" and dur < 0.08:
            v = "C"
        if v in OPEN_STEP and dur < 0.045:
            v = OPEN_STEP[v] if v != "B" else v
        if out and dur < frame_s * 0.9 and i + 1 < len(cues):
            continue  # shorter than a frame: the previous mouth holds
        if out and out[-1]["v"] == v:
            continue
        out.append({"t": c["t"], "v": v})
    return out


def _set(job_id: str, **kw: Any) -> None:
    with _LOCK:
        _JOBS[job_id].update(kw)
        _save(_JOBS[job_id])


def settle_frame_qa(video: Path, report: dict[str, Any], *, repaired: list[str] | None = None) -> dict[str, Any]:
    """Keep a finished MP4. Fail only when there is no video to show.

    A moustache that measures ``open 0.09 vs drawn 0.00`` used to mark the whole
    job failed after the file was already encoded. The warning stays on the job.
    """
    warnings = [note for note in (repaired or []) if note]
    if report.get("pass") and not warnings:
        return report
    if not report.get("pass"):
        warnings.append(
            f"frame mouth QA: {report.get('badFrames', 0)} bad frames; {report.get('examples', [])[:3]}"
        )
    if video.is_file() and video.stat().st_size > 0:
        return {**report, "degraded": not report.get("pass"), "warnings": warnings}
    summary = warnings[-1] if warnings else "frame mouth QA failed"
    raise RuntimeError(summary.replace("frame mouth QA:", "frame mouth QA failed:", 1))


def _repair_cast_mouths(skins: list[Path | None]) -> list[str]:
    notes: list[str] = []
    for skin in filter(None, skins):
        for view_name in ("front", "left", "right"):
            notes.extend(frameqa.repair_black_bar_visemes(skin / "views" / view_name))
            notes.extend(frameqa.repair_closed_visemes(skin / "views" / view_name))
    return notes


def _actor(skin: Path | None):
    """The character-page compositor for a finished pack, or None."""
    if skin is None:
        return None
    from . import puppet_actor  # noqa: PLC0415

    return puppet_actor.load(skin)


def _rig_views(skin: Path | None, template: str, idx: int, scenario: str = "studio") -> dict[str, scene.RigView] | None:
    if skin is None:
        return None
    out = {}
    for view in ("front", "left", "right"):
        if not (skin / "views" / view / "view.json").is_file():
            continue
        data = rig.load_view(skin, view)
        out[view] = scene.load_rig_view(data, scene.fit_scale(data["canvas"]["h"], template, idx),
                                         scene.light(scenario, template, idx))
    return out or None


def _run(job_id: str, req: dict[str, Any], base_url: str) -> None:
    from animation.parametric.renderer import AnimationRenderer  # noqa: PLC0415

    started = time.perf_counter()
    try:
        _set(job_id, status="running", progress=0.05)
        chars = req.get("characters") or []
        if not chars:
            raise ValueError("characters is required")
        requested_template = str(req.get("template") or "solo").lower()
        requested_template = {"dialogo": "dialogue", "diálogo": "dialogue", "dialog": "dialogue",
                              "monologue": "solo", "monólogo": "solo", "monologo": "solo"}.get(
                                  requested_template, requested_template)
        template = requested_template if requested_template in (*scene.PLACES, "dialogue") else "solo"
        scene_template = "debate" if template == "dialogue" else template
        scenario = req.get("scenario") if req.get("scenario") in scene.SCENARIOS else "studio"
        lang = languages.requested(req)
        language = languages.profile(lang)
        default_topic = (
            "inteligência artificial" if language.script == "pt-BR"
            else "artificial intelligence" if language.script == "en-US"
            else "AI"
        )
        topic = (req.get("topic") or default_topic).strip()[:200]
        owner_id = req.get("owner") if isinstance(req.get("owner"), str) else None
        work = settings.data_dir() / owner.job_rel(owner_id, job_id)
        work.mkdir(parents=True, exist_ok=True)
        mode = "deep" if req.get("personaMode") == "deep" else "quick"
        art = styles.pick(req.get("style") or (chars[0].get("artStyle") if chars else None))
        tone = styles.pick_tone(req.get("tone"))
        objective = styles.pick_objective(req.get("objective"))
        try:
            target_duration = max(10.0, min(180.0, float(req.get("duration") or 45)))
        except (TypeError, ValueError):
            target_duration = 45.0
        fmt = "9:16" if req.get("format") == "9:16" else "16:9"
        n = len(chars) if template == "dialogue" else (2 if template == "debate" else 1)
        cast = [chars[min(i, len(chars) - 1)] for i in range(n)]
        skins = [characters.find_skin(str(c.get("id") or ""), owner_id) for c in cast]
        voices = casting.cast(cast, lang, req.get("voices"))
        # One short take measures this cast's real pace so the beat plan is not
        # built on a word-count guess that runs long.
        voices_down: set[str] = set()
        words_per_s, voice_notes = _probe_voices(voices, lang, work, voices_down)
        with personas.user_scope(req.get("personaUser") if isinstance(req.get("personaUser"), str) else None):
            written = scripts.write(
                template, topic, [str(c.get("name") or "") for c in chars], language.script, mode=mode,
                tone=tone, objective=objective, duration=target_duration, words_per_s=words_per_s,
            )
        lines = written["lines"]
        script_dump = {
            "lines": lines,
            "scriptQA": written.get("scriptQA"),
            "writer": written.get("writer"),
            "topic": written.get("topic"),
            "estimatedDurationS": written.get("estimatedDurationS"),
        }
        (work / "script.json").write_text(
            json.dumps(script_dump, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        qa = written.get("scriptQA") or {}
        if qa.get("pass") is False:
            (work / "script.failed.json").write_text(json.dumps({
                **script_dump,
                "problems": list(qa.get("problems") or []),
            }, ensure_ascii=False, indent=2), encoding="utf-8")
        scripts.require_passing_script(written, template)
        # Silence for the film titles: a cold open before the first line, a beat before each new act
        # (the dip and its chapter card) and the end card after the last line (see titles.py).
        silence = lambda s: np.zeros(int(s * SAMPLE_RATE), dtype=np.int16)  # noqa: E731
        # A line keeps the index of its own take. Two lines can share a text and still be
        # voiced at different rates, so the text does not identify the audio.
        slots = [min(int(planned["speaker"]), len(voices) - 1) for planned in lines]
        spoken: dict[int, dict[str, Any]] = {}
        while len(spoken) < len(lines):
            i = next(k for k in range(len(lines)) if k not in spoken)
            planned = lines[i]
            mp3, clip = work / f"line_{i}.mp3", work / f"line_{i}.wav"
            try:
                pcm, rate = _voice_line(planned["text"], voices[slots[i]], mp3, clip, planned["maxS"],
                                        int(planned.get("rateAdj", 0)))
            except Exception as exc:  # noqa: BLE001 — only a dead voice is replaced
                if not _voice_down(exc):
                    raise
                voice_notes.append(_recast(voices, slots[i], lang, voices_down, exc))
                # A character keeps one voice: its earlier lines are spoken again.
                spoken = {k: take for k, take in spoken.items() if slots[k] != slots[i]}
                continue
            spoken[i] = {"pcm": pcm, "rate": rate}
            _set(job_id, progress=0.1 + 0.2 * len(spoken) / max(1, len(lines)))
        takes: list[dict[str, Any]] = [spoken[i] for i in range(len(lines))]
        for i, planned in enumerate(lines):
            planned["_take"] = i

        def _respeak(text: str, line: dict[str, Any]) -> float:
            speaker = int(line["speaker"])
            slot = len(takes)
            mp3, clip = work / f"line_fit_{slot}.mp3", work / f"line_fit_{slot}.wav"
            pcm, rate = _voice_line(
                text, voices[min(speaker, len(voices) - 1)], mp3, clip,
                float(line.get("maxS") or 8.0), int(line.get("rateAdj", 0)),
            )
            line["_take"] = slot
            takes.append({"pcm": pcm, "rate": rate})
            return len(pcm) / SAMPLE_RATE

        lines, speech = fit_measured_duration(
            lines, [len(item["pcm"]) / SAMPLE_RATE for item in takes], target_duration, _respeak,
            rewrite=scripts.rewrite_for_duration if written.get("writer") in {"deepseek", "gemini"} else None,
        )
        voiced: list[dict[str, Any]] = []
        for planned, seconds in zip(lines, speech):
            item = takes[int(planned.pop("_take"))]
            # The take is the whole sentence. A shorter clock only happens when
            # that sentence was synthesized again, never by slicing the waveform.
            if abs(len(item["pcm"]) / SAMPLE_RATE - seconds) > 0.05:
                raise RuntimeError("duration fit returned a take that was not re-synthesized")
            voiced.append(item)
        sync_line_takes(work, [item["pcm"] for item in voiced])
        pcm_parts, script, sources, t = [silence(titles.TITLE_S)], [], set(), titles.TITLE_S
        for i, planned in enumerate(lines):
            speaker = planned["speaker"]
            if i and planned.get("act") and planned.get("act") != lines[i - 1].get("act"):
                pcm_parts.append(silence(titles.ACT_GAP_S))
                t += titles.ACT_GAP_S
            pcm, rate = voiced[i]["pcm"], voiced[i]["rate"]
            dur = len(pcm) / SAMPLE_RATE
            clip = work / f"line_{i}.wav"
            cues, src = line_visemes(clip, planned["text"], t, language.rhubarb)
            sources.add(src)
            gap_s = planned.get("pauseAfterS", GAP_S)
            skin = skins[min(int(speaker), len(skins) - 1)]
            available = None
            if skin is not None:
                available = tuple(
                    name for name in ("front", "left", "right")
                    if (skin / "views" / name / "view.json").is_file()
                )
            script.append({**planned, "startMs": int(t * 1000), "endMs": int((t + dur) * 1000),
                           "visemes": cues, "view": line_view(
                               template, speaker, i, planned.get("beat", ""), available=available,
                           ), "ttsRate": rate})
            pcm_parts += [pcm, np.zeros(int(gap_s * SAMPLE_RATE), dtype=np.int16)]
            t += dur + gap_s
            _set(job_id, progress=0.3 + 0.2 * (i + 1) / max(1, len(lines)))
        track = np.concatenate(pcm_parts + [silence(titles.END_S)])
        audio = work / "voice.wav"
        _write_pcm(audio, track)
        duration = len(track) / SAMPLE_RATE
        rigs = [_rig_views(skin, scene_template, i, scenario) for i, skin in enumerate(skins)]
        actors = [_actor(skin) for skin in skins]
        disclaimer = (
            PARODY_DISCLAIMER if language.script == "pt-BR"
            else PARODY_DISCLAIMER_EN if language.script == "en-US"
            else ""
        )
        sc = scene.Scene(template=scene_template, scenario=scenario, rigs=rigs, script=script, envelope=envelope(track),
                         env_fps=ENV_FPS, duration_s=duration, disclaimer=disclaimer,
                         names=[str(c.get("name") or "") for c in cast], roles=[role_line(c, template, written["topic"], lang) for c in cast], lang=lang, fmt=fmt, style=art,
                         topic=written["topic"], actors=actors)
        video = work / "preview.mp4"
        _set(job_id, progress=0.55)
        qa_warnings: list[str] = []
        mouth_problems = [
            problem
            for skin in filter(None, skins)
            for view_name in ("front", "left", "right")
            if (problem := frameqa.preflight_happy(skin / "views" / view_name))
        ]
        if mouth_problems:
            repaired = _repair_cast_mouths(skins)
            qa_warnings.extend(repaired or [f"mouth preflight: {problem}" for problem in mouth_problems[:3]])
            if repaired:
                rigs = [_rig_views(skin, scene_template, i, scenario) for i, skin in enumerate(skins)]
                actors = [_actor(skin) for skin in skins]
                sc = scene.Scene(template=scene_template, scenario=scenario, rigs=rigs, script=script, envelope=envelope(track),
                                 env_fps=ENV_FPS, duration_s=duration, disclaimer=disclaimer,
                                 names=[str(c.get("name") or "") for c in cast], roles=[role_line(c, template, written["topic"], lang) for c in cast], lang=lang, fmt=fmt, style=art,
                                 topic=written["topic"], actors=actors)

        def _encode(scene_now: scene.Scene) -> None:
            with _RENDER_LOCK:
                AnimationRenderer(width=scene_now.OW, height=scene_now.OH, fps=scene.FPS).render(
                    frame_iter=scene_now.frames(), audio_path=audio, output_path=video, duration_s=duration,
                    preset="veryfast", crf=20, gop=48, tune="animation", threads=2, deterministic=True,
                    encode_timeout_s=900, retain_frames=False,
                )

        _encode(sc)
        # Decode the MP4 and verify mouths. A bad moustache layer is repaired once.
        # If a video still exists, the job finishes with warnings instead of failing closed.
        trace = {"fps": scene.FPS, "size": [sc.OW, sc.OH], "frames": sc.trace,
                 "speech": [{"start": s["startMs"] / 1000, "end": s["endMs"] / 1000, "speaker": s["speaker"]} for s in script]}
        (work / "frames.json").write_text(json.dumps(trace))
        frame_qa = frameqa.check(video, trace)
        if not frame_qa["pass"]:
            repaired = _repair_cast_mouths(skins)
            if repaired:
                qa_warnings.extend(repaired)
                rigs = [_rig_views(skin, scene_template, i, scenario) for i, skin in enumerate(skins)]
                actors = [_actor(skin) for skin in skins]
                sc = scene.Scene(template=scene_template, scenario=scenario, rigs=rigs, script=script, envelope=envelope(track),
                                 env_fps=ENV_FPS, duration_s=duration, disclaimer=disclaimer,
                                 names=[str(c.get("name") or "") for c in cast], roles=[role_line(c, template, written["topic"], lang) for c in cast], lang=lang, fmt=fmt, style=art,
                                 topic=written["topic"], actors=actors)
                _encode(sc)
                trace = {"fps": scene.FPS, "size": [sc.OW, sc.OH], "frames": sc.trace,
                         "speech": [{"start": s["startMs"] / 1000, "end": s["endMs"] / 1000, "speaker": s["speaker"]} for s in script]}
                (work / "frames.json").write_text(json.dumps(trace))
                frame_qa = frameqa.check(video, trace)
        frame_qa = settle_frame_qa(video, frame_qa, repaired=qa_warnings)
        (work / "frame_qa.json").write_text(json.dumps(frame_qa, indent=2))
        files = f"{base_url}/v1/files/{owner.job_rel(owner_id, job_id)}"
        result = {
            "template": template, "scenario": scenario, "characters": chars,
            "script": script, "durationMs": int(duration * 1000), "audioUrl": f"{files}/voice.wav",
            "videoUrl": f"{files}/preview.mp4", "disclaimer": disclaimer,
            # Additive: which viseme source ran, and which characters had a core rig.
            "visemeSource": sorted(sources), "rigged": [r is not None for r in rigs],
            # Additive: who wrote the script and the persona sheets behind the quotes.
            "format": fmt, "width": sc.OW, "height": sc.OH,
            "voices": [
                {
                    k: v[k]
                    for k in (
                        "voice", "voiceId", "label", "gender", "language",
                        "pitchHz", "ratePct", "auto", "traits",
                    )
                }
                for v in voices
            ],
            "writer": written["writer"], "scriptCost": written["scriptCost"],
            "topic": written["topic"], "personas": written["personas"],
            "personaMode": mode,
            **({"scriptQA": written["scriptQA"]} if "scriptQA" in written else {}),
            "style": art,
            "tone": tone,
            "objective": objective,
            "targetDurationMs": int(target_duration * 1000),
            "type": req.get("type") or ("stick" if all(c.get("type") == "stick" for c in cast) else "rig"),
            "cameraPlan": sc.camera_plan(),
            "frameQa": frame_qa,
            "frameQaUrl": f"{files}/frame_qa.json",
            "warnings": [*req.get("hostNotes", []), *voice_notes, *(frame_qa.get("warnings") or [])],
            "language": lang,
            "rhubarbRecognizer": language.rhubarb,
        }
        # Another instance answers the next poll, so the files go out before "done" does.
        for name in ("preview.mp4", "voice.wav", "frame_qa.json"):
            objects.push_file(work / name)
        _set(job_id, status="done", progress=1.0, result=result, warnings=result.get("warnings") or [])
        telemetry.record(
            "render",
            latency_ms=(time.perf_counter() - started) * 1000,
            script_qa=written.get("scriptQA"),
            frame_qa=frame_qa,
            artifact=video,
            metadata={
                "jobId": job_id, "template": template, "language": lang,
                "durationMs": result["durationMs"], "test": bool(settings.force_mock()),
            },
        )
    except Exception as exc:  # noqa: BLE001 — surfaced on the job
        _LOG.exception("render job %s failed", job_id)
        _set(job_id, status="failed", code=_failure_code(exc), error=(str(exc) or type(exc).__name__)[:500])
        telemetry.record(
            "render", latency_ms=(time.perf_counter() - started) * 1000,
            status="failed", metadata={"jobId": job_id, "errorType": type(exc).__name__},
        )


def _fit_host(req: dict[str, Any]) -> dict[str, Any]:
    """Shorten an episode this host could not finish in one invocation, and say so."""
    limit = serverless.max_duration_s()
    try:
        asked = float(req.get("duration") or 45)
    except (TypeError, ValueError):
        return req
    if limit is None or asked <= limit:
        return req
    return req | {"duration": limit, "hostNotes": [f"duration limited to {limit:g}s on this host ({asked:g}s requested)"]}


def submit(req: dict[str, Any], base_url: str) -> dict[str, Any]:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is not installed")
    from .spend.guard import current, pack_frame  # noqa: PLC0415

    req = _fit_host({key: value for key, value in req.items() if key != "hostNotes"})

    job_id = uuid.uuid4().hex[:12]
    frame = current()
    if frame is not None:
        frame.job_id = job_id
    owner_id = req.get("owner") if isinstance(req.get("owner"), str) else None
    job: dict[str, Any] = {"id": job_id, "status": "queued", "progress": 0.0, "_owner": owner_id}
    if serverless.enabled():
        if frame is None or owner_id is None:
            raise RuntimeError("a serverless render needs an owner and a spend frame")
        job_rows.create(_public_job(job), owner_id, {"request": req, "baseUrl": base_url, "frame": pack_frame(frame)})
        _offer(job_id, base_url)
        return _public_job(job)
    if frame is not None:
        job["_frame"] = frame
    with _LOCK:
        _JOBS[job_id] = job
        _save(job)
    ctx = contextvars.copy_context()
    threading.Thread(target=ctx.run, args=(_run, job_id, req, base_url), daemon=True).start()
    return _public_job(job)


def _offer(job_id: str, base_url: str) -> None:
    if job_rows.take_dispatch(job_id):
        serverless.dispatch(job_id, base_url)


def run_queued(job_id: str) -> str:
    """Render one queued job inside the current request. ``busy`` leaves it queued."""
    from .spend.guard import frame_scope, reopen_frame  # noqa: PLC0415

    if not _WORKER.acquire(blocking=False):
        return "busy"
    try:
        claimed = job_rows.claim(job_id)
        if claimed is None:
            return "skipped"
        job, task = claimed
        frame = reopen_frame(task["frame"])
        with _LOCK:
            _JOBS[job_id] = job | {"status": "running", "_owner": task["request"]["owner"], "_frame": frame}
        try:
            with frame_scope(frame):
                _run(job_id, task["request"], task["baseUrl"])
        finally:
            with _LOCK:
                _JOBS.pop(job_id, None)
        return "ran"
    finally:
        _WORKER.release()


def _get_row(job_id: str, owner_id: str | None) -> dict[str, Any] | None:
    from .spend import contract  # noqa: PLC0415

    if owner_id is None or not _JOB_ID.match(job_id or ""):
        return None
    found = job_rows.read(job_id, owner_id)
    if found is None:
        return None
    job, task = found
    if job["status"] == "queued":
        _offer(job_id, task["baseUrl"])
    job.setdefault("usage", contract.empty(task["frame"]["request_id"], owner_id, job_id))
    _point_at_owner(job, owner_id)
    return job


def get(job_id: str, owner_id: str | None = None) -> dict[str, Any] | None:
    """The job for this owner, including usage when a spend frame or ledger row exists."""
    if serverless.enabled():
        return _get_row(job_id, owner_id)
    from .spend import contract, ledger  # noqa: PLC0415
    from .spend.guard import ref_hash, user_hash  # noqa: PLC0415

    with _LOCK:
        job = _JOBS.get(job_id)
        if job is not None and job.get("_owner") != owner_id:
            job = None
        if job is None:
            job = _load(owner_id, job_id)
            if job is not None:
                _JOBS[job_id] = job
        stored = None if job is None else dict(job)
    if stored is not None:
        frame = stored.pop("_frame", None)
        public = _public_job(stored)
        if frame is not None:
            public["usage"] = contract.document(frame, job_id)
        elif "usage" not in public:
            public["usage"] = contract.empty("unknown", owner_id or "unknown", job_id)
        _point_at_owner(public, owner_id)
        _hide_missing_preview(public, _job_dir(owner_id, job_id))
        return public
    rows = ledger.rows_for_job(ref_hash(job_id) or "")
    if not rows:
        return None
    expected = owner_id if owner_id is not None else user_hash("anonymous")
    if str(rows[0].get("user_id") or "") != expected:
        return None
    return {
        "id": job_id,
        "status": "unknown",
        "progress": 0.0,
        "usage": contract.from_rows(
            rows,
            request_id=str(rows[0].get("request_id") or "unknown"),
            user_ref=str(rows[0].get("user_id") or "unknown"),
            job_id=job_id,
        ),
    }


def _public(job_id: str) -> dict[str, Any]:
    with _LOCK:
        job = _JOBS.get(job_id) or {}
        return _public_job(job)


def keep_usage(owner_id: str | None, job_id: str, usage: dict[str, Any]) -> dict[str, Any]:
    """Store usage once, on the owner's job file."""
    if serverless.enabled():  # the worker request stores it with the result
        return usage
    with _LOCK:
        job = _JOBS.get(job_id)
        if job is None or job.get("_owner") != owner_id:
            job = _load(owner_id, job_id)
            if job is None:
                return usage
            _JOBS[job_id] = job
        if not isinstance(job.get("usage"), dict):
            job["usage"] = usage
            _save(job)
        return job["usage"]


def _job_dir(owner_id: str | None, job_id: str) -> Path | None:
    if not isinstance(job_id, str) or not _JOB_ID.match(job_id):
        return None
    return settings.data_dir() / owner.job_rel(owner_id, job_id)


def _save(job: dict[str, Any]) -> None:
    if serverless.enabled():
        from .spend import contract  # noqa: PLC0415

        usage = contract.publish(contract.document(job["_frame"], job["id"]), job_id=job["id"])
        job_rows.save(_public_job(job) | {"usage": usage})
        return
    owner_id = job.get("_owner") if isinstance(job.get("_owner"), str) else None
    directory = _job_dir(owner_id, str(job.get("id") or ""))
    if directory is None:
        return
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "job.json").write_text(
        json.dumps(_public_job(job), ensure_ascii=False), encoding="utf-8",
    )


def _load(owner_id: str | None, job_id: str) -> dict[str, Any] | None:
    directory = _job_dir(owner_id, job_id)
    if directory is None:
        return None
    path = directory / "job.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("id") != job_id:
        return None
    data["_owner"] = owner_id
    _hide_missing_preview(data, directory)
    return data


def _point_at_owner(job: dict[str, Any], owner_id: str | None) -> None:
    """An owned preview URL stays under that user's tree, never loose ``jobs/``."""
    if not isinstance(owner_id, str) or not owner_id:
        return
    result = job.get("result")
    if not isinstance(result, dict):
        return
    rel = owner.job_rel(owner_id, str(job.get("id") or ""))
    for key in ("videoUrl", "audioUrl", "frameQaUrl"):
        url = result.get(key)
        if not isinstance(url, str) or "/v1/files/" not in url:
            continue
        head, tail = url.split("/v1/files/", 1)
        name = tail.rsplit("/", 1)[-1]
        if not name or name in {".", ".."} or "/" in name or "\\" in name:
            result.pop(key, None)
            continue
        result[key] = f"{head}/v1/files/{rel}/{name}"


def _hide_missing_preview(job: dict[str, Any], directory: Path | None) -> None:
    """A poll with no MP4 is not a finished preview."""
    if directory is None:
        return
    video = directory / "preview.mp4"
    if video.is_file() and video.stat().st_size > 0:
        return
    result = job.get("result")
    if isinstance(result, dict):
        result.pop("videoUrl", None)
        result.pop("audioUrl", None)
        result.pop("frameQaUrl", None)
    if job.get("status") == "done":
        job["status"] = "failed"
        job["error"] = "preview missing"


def _public_job(job: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in job.items() if not str(key).startswith("_")}
