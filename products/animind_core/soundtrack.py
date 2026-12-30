"""Join finished chapters into one MP4, with an optional music bed under the voice.

The video packets are copied. The audio is built once for the whole episode, on
the picture's clock: each chapter's voice is padded or cut to exactly its own
number of frames, so an error in one chapter cannot add up over fifteen minutes.
Nothing here knows about jobs, owners or spend.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

RATE = 48000
TARGET_LUFS = -14.0
PEAK = 0.84  # -1.5 dBFS, room for what AAC adds between samples
SEAM_S = 0.005  # each chapter's voice eases in and out this fast, so a cut waveform cannot click

# Music level against the voice's own speaking level.
REST_DB = -13.0
DUCKED_DB = -24.0
DUCK_LEAD_S = 0.3  # the bed is already down when a word starts
DUCK_HOLD_S = 0.6  # longer than the pause between sentences, so the bed does not pump
DUCK_EASE_S = 0.3
FADE_IN_S = 2.0
FADE_OUT_S = 4.0
LOOP_FADE_S = 2.0
MAX_BED_S = 900

_HOP = RATE // 100
_BLOCK = RATE * 10
_INTEGRATED = re.compile(r"\bI:\s*(-?\d+(?:\.\d+)?) LUFS")
# A playlist or a concat script could make ffmpeg open other files or addresses.
_ONLY_AUDIO = (
    "-protocol_whitelist", "file", "-format_whitelist", "wav,mp3,flac,ogg,aac,aiff,mov,mp4,m4a,matroska,webm",
)


@dataclass(frozen=True)
class Clip:
    """One finished chapter. ``audio`` is its lossless voice; without it the MP4's own track is used."""

    video: Path
    audio: Path | None = None


# ---------------------------------------------------------------- music bed

def calm_bed() -> np.ndarray:
    """A slow four-chord pad, 32 s, stereo int16. It loops without a seam.

    Original and synthesized here, so an episode carries no third-party music.
    """
    chord_s, ease_s = 8.0, 2.0
    chords = (
        (110.00, 220.00, 261.63, 329.63, 392.00),  # Am7
        (87.31, 174.61, 261.63, 329.63, 440.00),  # Fmaj7
        (130.81, 196.00, 261.63, 329.63, 493.88),  # Cmaj7
        (98.00, 196.00, 246.94, 293.66, 440.00),  # G9
    )
    total = int(len(chords) * chord_s * RATE)
    out = np.zeros((total, 2), dtype=np.float32)
    span = int((chord_s + ease_s) * RATE)
    t = np.arange(span, dtype=np.float32) / RATE
    rise = np.clip(t / ease_s, 0, 1)
    fall = np.clip((chord_s + ease_s - t) / ease_s, 0, 1)
    swell = np.sin(np.pi / 2 * rise) * np.sin(np.pi / 2 * fall)  # equal power across the overlap
    for index, notes in enumerate(chords):
        place = (int(index * chord_s * RATE) + np.arange(span)) % total
        for voice, hz in enumerate(notes):
            weight = 0.5 if voice == 0 else 1.0 / (1 + 0.35 * voice)
            shimmer = 1 + 0.12 * np.sin(2 * np.pi * (0.11 + 0.03 * voice) * t + voice)
            for side, detune in enumerate((-0.35, 0.35)):
                tone = sum(
                    level * np.sin(2 * np.pi * (hz * harmonic + detune) * t + voice * harmonic)
                    for harmonic, level in ((1, 1.0), (2, 0.22), (3, 0.06))
                )
                out[place, side] += weight * swell * shimmer * tone
    return (out / np.abs(out).max() * 0.6 * 32767).astype(np.int16)


def import_audio(source: Path, target: Path) -> None:
    """Turn a caller's audio file into our own AAC, at most fifteen minutes of it."""
    try:
        _ffmpeg(
            *_ONLY_AUDIO, "-i", str(source),
            "-map", "0:a:0", "-vn", "-t", str(MAX_BED_S), "-map_metadata", "-1",
            "-ac", "2", "-ar", str(RATE), "-c:a", "aac", "-b:a", "192k", str(target), timeout=90,
        )
    except RuntimeError as exc:
        raise ValueError("the music file is not readable audio") from exc


class _Bed:
    """A looped bed at a level set against the voice."""

    def __init__(self, samples: np.ndarray, voice_rms: float, total: int, *, seamless: bool) -> None:
        self.samples, self.total = samples, total
        self.fade = 0 if seamless else min(int(LOOP_FADE_S * RATE), len(samples) // 4)
        self.gain = voice_rms / max(_active_rms(samples), 1.0)

    def block(self, start: int, count: int) -> np.ndarray:
        x, n = self.samples, len(self.samples)
        if n >= self.total:
            return x[start:start + count].astype(np.float32) * self.gain
        period = n - self.fade
        at = np.arange(start, start + count)
        place = at % period
        out = x[place].astype(np.float32)
        joint = (at >= period) & (place < self.fade)
        if joint.any():
            mix = (place[joint] / self.fade * np.pi / 2).astype(np.float32)[:, None]
            out[joint] = out[joint] * np.sin(mix) + x[period + place[joint]] * np.cos(mix)
        return out * self.gain


def _active_rms(samples: np.ndarray) -> float:
    """Level of the parts that make sound. Silence around them does not count."""
    power = []
    for start in range(0, len(samples) - _HOP + 1, _BLOCK):
        part = np.asarray(samples[start:start + _BLOCK], dtype=np.float32)
        usable = len(part) // _HOP * _HOP
        power.append((part[:usable].reshape(usable // _HOP, -1) ** 2).mean(axis=1))
    levels = np.concatenate(power) if power else np.zeros(1)
    loud = levels[levels > levels.max() * 1e-3]
    return float(np.sqrt(loud.mean())) if len(loud) else 0.0


def speaking(voice: np.ndarray) -> np.ndarray:
    """One flag per 10 ms: someone is talking."""
    usable = len(voice) // _HOP * _HOP
    levels = np.concatenate([
        np.sqrt((np.asarray(voice[start:start + _BLOCK], dtype=np.float32)[: usable - start]
                 .reshape(-1, _HOP) ** 2).mean(axis=1))
        for start in range(0, usable, _BLOCK)
    ]) if usable else np.zeros(1)
    return levels > max(120.0, 0.05 * float(np.percentile(levels, 95)))


def bed_gain(talk: np.ndarray, total_s: float) -> np.ndarray:
    """Bed gain per 10 ms: down around speech, up in the gaps, faded at both ends."""
    lead, hold = round(DUCK_LEAD_S * 100), round(DUCK_HOLD_S * 100)
    edges = np.zeros(len(talk) + 1)
    on = np.flatnonzero(talk)
    np.add.at(edges, np.maximum(0, on - lead), 1)
    np.add.at(edges, np.minimum(len(talk), on + hold + 1), -1)
    ducked = np.cumsum(edges)[:-1] > 0
    level = np.where(ducked, DUCKED_DB, REST_DB)
    width = round(DUCK_EASE_S * 100) | 1
    level = np.convolve(np.pad(level, width // 2, mode="edge"), np.ones(width) / width, mode="valid")
    t = np.arange(len(level)) / 100
    fade_in, fade_out = min(FADE_IN_S, total_s / 4), min(FADE_OUT_S, total_s / 4)
    ends = np.clip(t / fade_in, 0, 1) * np.clip((total_s - 0.05 - t) / fade_out, 0, 1)
    return (10 ** (level / 20) * np.sin(np.pi / 2 * ends)).astype(np.float32)


# ---------------------------------------------------------------- join

def join(
    clips: list[Clip],
    out: Path,
    *,
    bed: Path | bool = False,
    progress: Callable[[float], None] = lambda _done: None,
) -> dict[str, Any]:
    """Write ``clips`` as one MP4. ``bed`` is a music file, ``True`` for the synthesized one, or ``False``.

    ``progress`` is called every few seconds, also inside a step. An exception it raises stops the join.
    """
    if not clips:
        raise ValueError("there is nothing to join")
    began = time.perf_counter()
    reached_step = 0.0

    def step(done: float | None = None) -> None:
        nonlocal reached_step
        reached_step = reached_step if done is None else done
        progress(reached_step)

    looks = [_look(clip.video) for clip in clips]
    size = {(look["width"], look["height"], look["fps"]) for look in looks}
    if len(size) != 1:
        raise ValueError("the chapters differ in size or frame rate")
    fps = looks[0]["fps"]
    frames = [look["frames"] for look in looks]
    total = round(Fraction(sum(frames) * RATE) / fps)
    copied = len({look["codec"] for look in looks}) == 1
    timing = {"probeS": time.perf_counter() - began}
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="animind_join_", dir=out.parent) as folder:
        work = Path(folder)
        mark = time.perf_counter()
        voice_file = work / "voice.s16"
        with voice_file.open("wb") as sink:
            seen = 0
            for index, clip in enumerate(clips):
                start = round(Fraction(seen * RATE) / fps)
                seen += frames[index]
                _write_voice(clip.audio or clip.video, round(Fraction(seen * RATE) / fps) - start, sink)
                step(0.35 * (index + 1) / len(clips))
        voice = np.memmap(voice_file, dtype=np.int16, mode="r")
        timing["voiceS"] = time.perf_counter() - mark

        mark = time.perf_counter()
        mix = _mixer(voice, bed, total, work, step)
        reached, gain = _loudness(mix, None), 0.0
        step(0.45)
        if reached > -60:  # silence stays silence
            gain = min(30.0, TARGET_LUFS - reached)
            # The limiter takes some loudness back, so the gain is corrected once through it.
            gain += TARGET_LUFS - _loudness(mix, gain)
        step(0.55)
        track = work / "track.m4a"
        reached = _loudness(mix, gain, track)
        step(0.85)
        timing["audioS"] = time.perf_counter() - mark

        mark = time.perf_counter()
        joined = work / "joined.mp4"
        if copied:
            listing = work / "clips.txt"
            listing.write_text("".join(
                f"file {_quoted(clip.video)}\nduration {float(count / fps):.9f}\n"
                for clip, count in zip(clips, frames)
            ), encoding="utf-8")
            # Without -copyts the AAC priming in front of a chapter's own track starts the picture 23 ms late.
            picture = ["-copyts", "-f", "concat", "-safe", "0", "-i", str(listing), "-i", str(track), "-map", "0:v:0",
                       "-c:v", "copy"]
        else:
            picture = [part for clip in clips for part in ("-i", str(clip.video))]
            chain = "".join(f"[{index}:v:0]" for index in range(len(clips))) + f"concat=n={len(clips)}[v]"
            picture += ["-i", str(track), "-filter_complex", chain, "-map", "[v]", "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]
        _ffmpeg(
            *picture, "-map", f"{1 if copied else len(clips)}:a:0", "-c:a", "copy",
            "-movflags", "+faststart", str(joined), timeout=280,
        )
        timing["muxS"] = time.perf_counter() - mark
        joined.replace(out)
    step(1.0)
    timing["totalS"] = time.perf_counter() - began
    return {
        "durationS": float(sum(frames) / fps), "frames": sum(frames),
        "width": looks[0]["width"], "height": looks[0]["height"],
        "lufs": reached, "videoCopied": copied, "bytes": out.stat().st_size,
        "timing": {key: round(value, 2) for key, value in timing.items()},
    }


def _look(video: Path) -> dict[str, Any]:
    got = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_data_hash", "md5", "-show_entries",
         "stream=codec_name,width,height,avg_frame_rate,nb_frames,time_base,extradata_hash", "-of", "json", str(video)],
        capture_output=True, timeout=60, check=False,
    )
    streams = json.loads(got.stdout or b"{}").get("streams") if got.returncode == 0 else None
    if not streams or not int(streams[0].get("nb_frames") or 0):
        raise ValueError(f"{video.name} has no readable video")
    row = streams[0]
    return {
        "width": row["width"], "height": row["height"], "fps": Fraction(row["avg_frame_rate"]),
        "frames": int(row["nb_frames"]),
        # Packets can only be copied behind one header, so the decoder setup has to be the same.
        "codec": (row["codec_name"], row["time_base"], row.get("extradata_hash")),
    }


def _write_voice(source: Path, samples: int, sink: Any) -> None:
    raw = _ffmpeg("-i", str(source), "-map", "0:a:0", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-", timeout=120)
    pcm = np.frombuffer(raw[: len(raw) // 2 * 2], dtype=np.int16)[:samples].astype(np.float32)
    ease = min(int(SEAM_S * RATE), len(pcm) // 2)
    if ease:
        ramp = np.linspace(0, 1, ease, dtype=np.float32)
        pcm[:ease] *= ramp
        pcm[-ease:] *= ramp[::-1]
    sink.write(pcm.astype(np.int16).tobytes())
    sink.write(bytes(2 * (samples - len(pcm))))


def _mixer(voice: np.ndarray, bed: Path | bool, total: int, work: Path,
           alive: Callable[[], None]) -> Callable[[], Iterator[np.ndarray]]:
    music, gain = None, np.zeros(1, dtype=np.float32)
    if bed:
        if bed is True:
            samples = calm_bed()
        else:
            raw = work / "bed.s16"
            _ffmpeg(*_ONLY_AUDIO, "-i", str(bed), "-map", "0:a:0", "-t", str(MAX_BED_S),
                    "-ac", "2", "-ar", str(RATE), "-f", "s16le", str(raw), timeout=120)
            if raw.stat().st_size < 4 * RATE:
                raise ValueError("the music file is shorter than one second")
            samples = np.memmap(raw, dtype=np.int16, mode="r").reshape(-1, 2)
        talk = speaking(voice)
        # With nobody talking there is no level to follow; about -23 dBFS is ordinary speech.
        level = _active_rms(voice[:, None]) if talk.any() else 2300.0
        music = _Bed(samples, level, total, seamless=bed is True)
        gain = bed_gain(talk, total / RATE)

    def blocks() -> Iterator[np.ndarray]:
        for start in range(0, total, _BLOCK):
            count = min(_BLOCK, total - start)
            out = np.repeat(np.asarray(voice[start:start + count], dtype=np.float32)[:, None], 2, axis=1)
            if music is not None:
                at = (np.arange(start, start + count) - _HOP / 2) / _HOP
                out += music.block(start, count) * np.interp(at, np.arange(len(gain)), gain).astype(np.float32)[:, None]
            alive()
            yield out / 32768.0

    return blocks


def _loudness(mix: Callable[[], Iterator[np.ndarray]], gain_db: float | None, out: Path | None = None) -> float:
    """Integrated loudness of the mix, raised by ``gain_db`` and limited. With ``out`` it is also encoded."""
    filters = ["ebur128=framelog=verbose"]
    if gain_db is not None:
        filters[:0] = [f"volume={gain_db:.3f}dB", f"alimiter=limit={PEAK}:level=0:attack=5:release=80"]
    target = ["-f", "null", "-"] if out is None else ["-c:a", "aac", "-b:a", "192k", "-ar", str(RATE), str(out)]
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(
            ["ffmpeg", "-y", "-hide_banner", "-nostats", "-f", "f32le", "-ar", str(RATE), "-ac", "2", "-i", "-",
             "-af", ",".join(filters), *target],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log,
        )
        assert proc.stdin is not None
        try:
            for block in mix():
                proc.stdin.write(block.tobytes())
            proc.stdin.close()
            proc.wait(timeout=120)
        except BrokenPipeError:
            proc.wait(timeout=30)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        log.seek(0)
        text = log.read().decode("utf-8", "ignore")
    found = _INTEGRATED.findall(text)
    if proc.returncode or not found:
        raise RuntimeError(f"ffmpeg could not master the audio: {text[-300:].strip()}")
    return float(found[-1]) if math.isfinite(float(found[-1])) else -70.0


def _quoted(path: Path) -> str:
    return "'" + str(path.resolve()).replace("'", "'\\''") + "'"


def _ffmpeg(*args: str, timeout: float) -> bytes:
    done = subprocess.run(["ffmpeg", "-y", "-v", "error", *args], capture_output=True, timeout=timeout, check=False)
    if done.returncode:
        raise RuntimeError(f"ffmpeg failed: {done.stderr.decode('utf-8', 'ignore')[-300:].strip()}")
    return done.stdout
