"""Joining chapters: one clock, a ducked bed, no seams. Real ffmpeg, no network."""
from __future__ import annotations

import json
import shutil
import subprocess
import wave

import numpy as np
import pytest

from products.animind_core import soundtrack

FPS, W, H = 24, 160, 90
VOICE_HZ, MUSIC_HZ = 300, 2500
VOICE_RATE = 24000

pytestmark = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg/ffprobe not installed",
)


def _chapter(folder, name, frames, spoken, *, codec=("-preset", "veryfast", "-crf", "20", "-tune", "animation"), size=(W, H)) -> soundtrack.Clip:
    """A clip that is white exactly while its 300 Hz voice speaks. ``spoken`` is in frames."""
    per_frame = VOICE_RATE // FPS
    voice = np.zeros(frames * per_frame, dtype=np.float32)
    pictures = np.full((frames, size[1], size[0]), 60, dtype=np.uint8)
    for first, last in spoken:
        t = np.arange((last - first) * per_frame) / VOICE_RATE
        voice[first * per_frame:last * per_frame] = 9000 * np.sin(2 * np.pi * VOICE_HZ * t)
        pictures[first:last] = 235
    folder.mkdir(parents=True, exist_ok=True)
    audio, video = folder / f"{name}.wav", folder / f"{name}.mp4"
    with wave.open(str(audio), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(VOICE_RATE)
        out.writeframes(voice.astype(np.int16).tobytes())
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{size[0]}x{size[1]}",
         "-r", str(FPS), "-i", "-", "-i", str(audio), "-c:v", "libx264", *codec, "-g", "48", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-ar", "44100", "-shortest", str(video)],
        input=pictures.tobytes(), check=True,
    )
    return soundtrack.Clip(video, audio)


def _tone(path, hz, seconds) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency={hz}:duration={seconds}", str(path)],
        check=True,
    )


def _streams(path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration,nb_frames", "-of", "json", str(path)],
        capture_output=True, check=True,
    ).stdout
    return {row["codec_type"]: row for row in json.loads(out)["streams"]}


def _sound(path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "48000", "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32)


def _brightness(path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vf", "scale=16:9", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, 16 * 9).mean(axis=1)


def _band(sound, start_s, end_s, hz) -> float:
    """RMS of one tone inside a window."""
    part = sound[int(start_s * 48000):int(end_s * 48000)]
    power = np.abs(np.fft.rfft(part * np.hanning(len(part)))) ** 2
    freqs = np.fft.rfftfreq(len(part), 1 / 48000)
    return float(np.sqrt(power[np.abs(freqs - hz) < 60].sum()) / len(part))


def _db(a, b) -> float:
    return 20 * np.log10(max(a, 1e-12) / max(b, 1e-12))


def _loudness(path) -> float:
    log = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vn", "-af", "ebur128=framelog=verbose", "-f", "null", "-"],
        capture_output=True, check=True, text=True,
    ).stderr
    return float(soundtrack._INTEGRATED.findall(log)[-1])


@pytest.fixture(scope="module")
def episode(tmp_path_factory):
    """Three chapters of odd lengths, joined over a loud caller-supplied file that is shorter than the episode."""
    folder = tmp_path_factory.mktemp("episode")
    plan = [(151, [(24, 60), (100, 140)]), (133, [(12, 50), (90, 121)]), (170, [(12, 48), (84, 130)])]
    clips = [_chapter(folder, f"c{i}", frames, spoken) for i, (frames, spoken) in enumerate(plan)]
    music = folder / "music.mp3"
    _tone(music, MUSIC_HZ, 7)
    steps: list[float] = []
    out = folder / "episode.mp4"
    report = soundtrack.join(clips, out, bed=music, progress=steps.append)
    spoken, offset = [], 0
    for frames, spans in plan:
        spoken += [((a + offset) / FPS, (b + offset) / FPS) for a, b in spans]
        offset += frames
    return {"out": out, "report": report, "spoken": spoken, "total": offset / FPS, "frames": offset, "steps": steps}


def test_the_joined_length_is_the_sum_of_the_chapters(episode):
    streams = _streams(episode["out"])
    assert int(streams["video"]["nb_frames"]) == episode["frames"]
    for kind in ("video", "audio"):
        assert abs(float(streams[kind]["duration"]) - episode["total"]) < 0.1
    assert abs(float(streams["video"]["duration"]) - float(streams["audio"]["duration"])) < 0.04
    assert episode["report"]["videoCopied"] is True
    assert episode["steps"] == sorted(episode["steps"]) and episode["steps"][-1] == 1.0


def test_picture_and_voice_stay_together_in_every_chapter(episode):
    light = _brightness(episode["out"]) > 150
    lit = np.flatnonzero(np.diff(light.astype(int)) == 1) + 1
    assert len(lit) == len(episode["spoken"])
    sound = _sound(episode["out"])
    for frame, (start, _end) in zip(lit, episode["spoken"]):
        near = sound[int((start - 0.2) * 48000):int((start + 0.2) * 48000)]
        chunks = near[: len(near) // 96 * 96].reshape(-1, 96)
        loud = np.sqrt((chunks ** 2).mean(axis=1))
        heard = start - 0.2 + np.argmax(loud > 0.4 * loud.max()) * 96 / 48000
        # Tighter than one frame: a picture that starts a frame late would still pass at 40 ms.
        assert abs(heard - frame / FPS) < 0.015, f"voice at {heard:.3f}s, picture at {frame / FPS:.3f}s"


def test_the_bed_stays_under_the_voice_and_rises_in_the_gaps(episode):
    sound = _sound(episode["out"])
    ducked = []
    for start, end in episode["spoken"]:
        voice, music = (_band(sound, start + 0.1, end - 0.1, hz) for hz in (VOICE_HZ, MUSIC_HZ))
        assert _db(voice, music) > 15
        ducked.append(music)
    # 0.6 s of hold and the ease back, then the bed is up until 0.3 s before the next word.
    gaps = [(a_end + 0.8, b_start - 0.5) for (_, a_end), (b_start, _) in zip(episode["spoken"], episode["spoken"][1:])]
    gaps = [gap for gap in gaps if gap[1] - gap[0] > 0.15]
    assert gaps
    assert min(_db(_band(sound, *gap, MUSIC_HZ), np.mean(ducked)) for gap in gaps) > 6


def test_the_bed_fades_in_and_out(episode):
    sound, total = _sound(episode["out"]), episode["total"]
    assert _db(_band(sound, 0.4, 0.7, MUSIC_HZ), _band(sound, 0.0, 0.1, MUSIC_HZ)) > 6
    assert np.abs(sound[int((total - 0.04) * 48000):int(total * 48000)]).max() < 0.003


def test_seams_have_no_black_frame_and_no_click(episode):
    assert _brightness(episode["out"]).min() > 40
    sound = _sound(episode["out"])
    seams = [151 / FPS, (151 + 133) / FPS]
    speech_step = np.abs(np.diff(sound[int(24 / FPS * 48000):int(60 / FPS * 48000)])).max()
    for at in seams:
        assert np.abs(np.diff(sound[int((at - 0.03) * 48000):int((at + 0.03) * 48000)])).max() < speech_step


def test_loudness_is_near_minus_fourteen(episode):
    assert abs(_loudness(episode["out"]) - soundtrack.TARGET_LUFS) < 1.0
    assert abs(episode["report"]["lufs"] - soundtrack.TARGET_LUFS) < 1.0
    assert np.abs(_sound(episode["out"])).max() < 1.0


def test_a_voice_cut_mid_wave_does_not_click_at_the_seam(tmp_path):
    clips = [_chapter(tmp_path, f"c{i}", 37, [(0, 37)]) for i in range(3)]
    out = tmp_path / "out.mp4"
    soundtrack.join(clips, out)
    sound = _sound(out)
    inside = np.abs(np.diff(sound[24000:48000])).max()
    for seam in (37 / FPS, 74 / FPS):
        assert np.abs(np.diff(sound[int((seam - 0.02) * 48000):int((seam + 0.02) * 48000)])).max() < 1.5 * inside


def test_a_join_can_be_stopped_in_the_middle_of_a_step(tmp_path):
    clip = _chapter(tmp_path, "c", 24 * 15, [(6, 300)])
    calls = []

    def stop(done):
        calls.append(done)
        if calls.count(done) > 1:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        soundtrack.join([clip, clip], tmp_path / "out.mp4", progress=stop)
    assert not (tmp_path / "out.mp4").exists()
    assert not list(tmp_path.glob("animind_join_*"))


def test_the_own_track_is_used_when_there_is_no_separate_voice(tmp_path):
    clips = [soundtrack.Clip(_chapter(tmp_path, f"c{i}", 30, [(6, 24)]).video) for i in range(3)]
    report = soundtrack.join(clips, tmp_path / "out.mp4", bed=True)
    assert report["durationS"] == pytest.approx(90 / FPS)
    assert abs(float(_streams(tmp_path / "out.mp4")["audio"]["duration"]) - 90 / FPS) < 0.04


def test_differently_encoded_chapters_are_encoded_again_and_sizes_must_match(tmp_path):
    first = _chapter(tmp_path, "a", 30, [(6, 24)])
    other = _chapter(tmp_path, "b", 30, [(6, 24)], codec=("-preset", "ultrafast"))
    report = soundtrack.join([first, other], tmp_path / "out.mp4")
    assert report["videoCopied"] is False
    assert len(_brightness(tmp_path / "out.mp4")) == 60
    tall = _chapter(tmp_path, "c", 30, [(6, 24)], size=(H + 6, W))
    with pytest.raises(ValueError, match="differ in size"):
        soundtrack.join([first, tall], tmp_path / "bad.mp4")
    assert not (tmp_path / "bad.mp4").exists()


def test_the_synthesized_bed_loops_without_a_step_and_is_repeatable():
    bed = soundtrack.calm_bed().astype(np.float32)
    assert bed.shape[1] == 2 and 0.2 < np.abs(bed).max() / 32767 < 0.7
    assert np.abs(bed[0] - bed[-1]).max() <= np.abs(np.diff(bed, axis=0)).max() * 1.5
    assert np.array_equal(bed, soundtrack.calm_bed())


def test_only_real_audio_is_imported(tmp_path):
    good = tmp_path / "upload"
    _tone(tmp_path / "tone.wav", 440, 2)
    good.write_bytes((tmp_path / "tone.wav").read_bytes())
    soundtrack.import_audio(good, tmp_path / "music.m4a")
    assert "audio" in _streams(tmp_path / "music.m4a")
    # A playlist would make ffmpeg open whatever it lists.
    for name, body in {
        "list.m3u8": f"#EXTM3U\n#EXTINF:2,\n{tmp_path / 'tone.wav'}\n#EXT-X-ENDLIST\n",
        "list.txt": f"ffconcat version 1.0\nfile '{tmp_path / 'tone.wav'}'\n",
        "note.mp3": "not audio",
    }.items():
        (tmp_path / name).write_text(body)
        with pytest.raises(ValueError, match="not readable audio"):
            soundtrack.import_audio(tmp_path / name, tmp_path / "never.m4a")
