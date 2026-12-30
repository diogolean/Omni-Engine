"""Offline monologue: front/3/4 cuts, nine Rhubarb visemes, one mouth, ffmpeg MP4."""
from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from products.animind_core import render, rig, scene
from products.animind_core.mouthset import VISEMES

PAID = (
    "GEMINI_API_KEY", "GOOGLE_API_KEY", "FAL_KEY", "REPLICATE_API_TOKEN",
    "TOGETHER_API_KEY", "OPENROUTER_API_KEY", "DEEPSEEK_API_KEY",
)


def _clear_paid(monkeypatch) -> None:
    for key in PAID:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ANIMIND_FORCE_MOCK", "1")
    monkeypatch.setenv("ANIMIND_PERSONAS_OFFLINE", "1")
    monkeypatch.delenv("ANIMIND_GENERATION", raising=False)


def _views(skin: Path) -> dict[str, scene.RigView]:
    out = {}
    for name in ("front", "left", "right"):
        data = rig.load_view(skin, name)
        out[name] = scene.load_rig_view(
            data, scene.fit_scale(data["canvas"]["h"], "solo", 0), scene.light("studio", "solo", 0),
        )
    return out


def _script() -> list[dict]:
    visemes = list(VISEMES)
    lines = []
    cursor = 0
    for index, beat in enumerate(("gancho", "tese", "argumento", "fechamento")):
        start = cursor
        end = start + 900
        cues = []
        for step, viseme in enumerate(visemes):
            cues.append({"t": round((start / 1000) + step * 0.09, 3), "v": viseme})
        lines.append({
            "speaker": 0,
            "text": f"Line {index} names the turn.",
            "kind": "paraphrase",
            "beat": beat,
            "startMs": start,
            "endMs": end,
            "view": render.line_view("solo", 0, index, beat, available=("front", "left", "right")),
            "visemes": cues,
        })
        cursor = end + 80
    return lines


def test_solo_line_view_cuts_front_and_three_quarter():
    available = ("front", "left", "right")
    views = [render.line_view("solo", 0, i, beat, available=available) for i, beat in enumerate(
        ("gancho", "tese", "argumento", "fechamento"),
    )]
    assert views[0] == "front"
    assert views[1] == "left"
    assert views[2] == "front"
    assert views[3] == "front"
    assert "left" in views and "front" in views
    assert render.line_view("solo", 0, 3, "argumento", available=available) == "right"
    assert render.line_view("solo", 0, 1, "tese", available=("left",)) == "left"
    assert render.line_view("monologue", 0, 1) == "left"


def test_scene_falls_back_when_the_wanted_view_is_missing(tmp_path, monkeypatch):
    _clear_paid(monkeypatch)
    rig.build_mock_rig("Ada", tmp_path, lambda path: str(path))
    loaded = _views(tmp_path)
    script = [{
        "speaker": 0, "text": "Turn.", "kind": "paraphrase", "beat": "tese",
        "startMs": 0, "endMs": 800, "view": "right",
        "visemes": [{"t": 0.0, "v": "C"}],
    }]
    built = scene.Scene(
        template="solo", scenario="studio",
        rigs=[{"left": loaded["left"]}],
        script=script, envelope=np.ones(120), env_fps=100, duration_s=0.9,
        disclaimer="Parody", names=["Ada"], roles=["Talk"], lang="en-US",
    )
    built.frame(0.2)
    assert built.trace[-1]["mouths"][0]["view"] == "left"
    assert built.trace[-1]["mouths"][0]["layers"] == 1


def _write_wav(path: Path, seconds: float, rate: int = 24000) -> None:
    n = int(seconds * rate)
    pcm = (np.sin(np.linspace(0, 40 * np.pi, n)) * 8000).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())


@pytest.mark.timeout(180)
def test_offline_monologue_smoke_angles_visemes_and_mp4(tmp_path, monkeypatch):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg/ffprobe not installed")
    _clear_paid(monkeypatch)
    rss_before = _rss_mib()
    skin = tmp_path / "ada"
    rig.build_mock_rig("Ada", skin, lambda path: str(path))
    loaded = _views(skin)
    for view in loaded.values():
        assert set(view.visemes) >= set(VISEMES)
        rest_xy = view.visemes["X"][1]
        sizes = {view.visemes[name][0].size for name in VISEMES}
        assert len(sizes) == 1
        for name in VISEMES:
            x, y = view.visemes[name][1]
            assert abs(x - rest_xy[0]) <= 4 and abs(y - rest_xy[1]) <= 4

    script = _script()
    duration = script[-1]["endMs"] / 1000 + 0.2
    built = scene.Scene(
        template="solo", scenario="studio", rigs=[loaded], script=script,
        envelope=np.ones(int(duration * 100) + 4), env_fps=100, duration_s=duration,
        disclaimer="Parody", names=["Ada"], roles=["A short monologue"], lang="en-US",
        fmt="16:9", style="cartoon", topic="a change of mind",
    )
    seen_views: set[str] = set()
    seen_visemes: set[str] = set()
    for line in script:
        t = line["startMs"] / 1000 + 0.05
        frame = built.frame(t)
        mouths = built.trace[-1]["mouths"]
        assert mouths, "monologue frame drew no mouth"
        assert all(item["layers"] == 1 for item in mouths)
        seen_views.add(mouths[0]["view"])
        seen_visemes.update(cue["v"] for cue in line["visemes"])
        arr = np.asarray(frame.convert("RGB"))
        assert arr.shape == (720, 1280, 3)
        assert float(arr.mean()) > 8
        puppet = built.trace[-1]["faces"][0]["puppet"]
        assert puppet["h"] > puppet["w"] * 0.7

    assert seen_views >= {"front", "left"}
    assert seen_visemes == set(VISEMES)

    wav = tmp_path / "mono.wav"
    mp4 = tmp_path / "mono.mp4"
    _write_wav(wav, duration)
    from animation.parametric.renderer import AnimationRenderer  # noqa: PLC0415

    AnimationRenderer(width=built.OW, height=built.OH, fps=12).render(
        frame_iter=built.frames(),
        audio_path=wav,
        output_path=mp4,
        duration_s=duration,
        preset="veryfast",
        crf=28,
        tune=None,
    )
    assert mp4.is_file() and mp4.stat().st_size > 1000
    probe = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height", "-of", "csv=p=0", str(mp4)],
        text=True,
    )
    assert "video" in probe and "1280" in probe and "720" in probe
    assert "audio" in probe
    peak = _rss_mib()
    assert peak < 2048, f"monologue smoke used {peak:.0f} MiB RSS"
    assert peak - rss_before < 1800


def _rss_mib() -> float:
    status = Path("/proc/self/status").read_text(encoding="utf-8")
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    return 0.0


def test_hard_cut_viseme_mix_holds_one_shape():
    cues = [{"t": i * 0.1, "v": viseme} for i, viseme in enumerate(VISEMES)]
    for i, viseme in enumerate(VISEMES):
        cur, prev, weight = scene.viseme_mix(cues, i * 0.1 + 0.01, scene.XFADE_S)
        assert cur == viseme
        assert weight == 1.0
        assert scene.XFADE_S == 0.0
        assert prev in VISEMES
