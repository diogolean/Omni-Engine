"""Frame QA fails a cropped head, a debug outline, a grey silhouette, and a missing set."""
from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest

from products.animind_core import frameqa

W, H, FPS = 160, 120, 24
HEAD = [40, 16, 120, 96]
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def _set_frame(*, head_cut: bool = False, debug: bool = False, silhouette: bool = False, missing: bool = False) -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    if missing:
        img[:] = (4, 4, 4)
    else:
        img[:] = (48, 52, 62)
        img[:28] = (70, 74, 88)
        img[28:70] = (42, 46, 56)
    if silhouette:
        img[16:96, 40:120] = (46, 46, 46)
    else:
        img[30:90, 50:110] = (214, 168, 140)
        img[48:58, 62:98] = (40, 28, 28)
    if head_cut:
        img[0:40, 50:110] = (214, 168, 140)
    if debug:
        img[16, 40:120] = (255, 0, 0)
        img[95, 40:120] = (255, 0, 0)
        img[16:96, 40] = (255, 0, 0)
        img[16:96, 119] = (255, 0, 0)
    return img


def _mp4(path, frames: list[np.ndarray]):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv444p", "-qp", "0", str(path)],
        input=b"".join(frame.tobytes() for frame in frames), check=True, timeout=60,
    )
    return path


def _trace(n: int, *, head=HEAD, silhouette: bool = False):
    faces = [{"char": 0, "blink": "open", "emotion": "neutro", "brows": [0, 0], "head": list(head)}]
    if silhouette:
        faces[0]["silhouette"] = True
    return {
        "fps": FPS, "size": [W, H],
        "frames": [{"t": round(i / FPS, 3), "takes": 1, "blur": 0.0, "mouths": [], "faces": faces} for i in range(n)],
    }


def test_picture_faults_name_each_buyer_failure():
    good = _set_frame()
    assert frameqa.picture_faults(good, _trace(1)["frames"][0], (W, H)) == []
    cropped = frameqa.picture_faults(_set_frame(head_cut=True), _trace(1, head=[40, 0, 120, 96])["frames"][0], (W, H))
    assert any("head cropped" in fault for fault in cropped)
    overlay = frameqa.picture_faults(_set_frame(debug=True), _trace(1)["frames"][0], (W, H))
    assert any("debug overlay" in fault for fault in overlay)
    grey = frameqa.picture_faults(_set_frame(silhouette=True), _trace(1)["frames"][0], (W, H))
    assert any("grey silhouette" in fault for fault in grey)
    empty = frameqa.picture_faults(_set_frame(missing=True), _trace(1)["frames"][0], (W, H))
    assert any("missing background" in fault for fault in empty)


def test_skin_filled_mouth_fixture_is_not_a_missing_set():
    skin = np.full((H, W, 3), (235, 195, 170), np.uint8)
    frame = {"t": 0.0, "takes": 1, "blur": 0.0, "mouths": [], "faces": []}
    assert frameqa.picture_faults(skin, frame, (W, H)) == []


@needs_ffmpeg
def test_frameqa_fails_a_cropped_head(tmp_path):
    video = _mp4(tmp_path / "crop.mp4", [_set_frame(head_cut=True)] * 8)
    out = frameqa.check(video, _trace(8, head=[40, 0, 120, 96]))
    assert not out["pass"]
    assert any("head cropped" in example[1] for example in out["examples"])


@needs_ffmpeg
def test_frameqa_fails_a_debug_outline(tmp_path):
    video = _mp4(tmp_path / "debug.mp4", [_set_frame(debug=True)] * 8)
    out = frameqa.check(video, _trace(8))
    assert not out["pass"]
    assert any("debug overlay" in example[1] for example in out["examples"])


@needs_ffmpeg
def test_frameqa_fails_a_grey_silhouette(tmp_path):
    video = _mp4(tmp_path / "grey.mp4", [_set_frame(silhouette=True)] * 8)
    out = frameqa.check(video, _trace(8, silhouette=True))
    assert not out["pass"]
    assert any("grey silhouette" in example[1] for example in out["examples"])


@needs_ffmpeg
def test_frameqa_fails_a_missing_background(tmp_path):
    video = _mp4(tmp_path / "void.mp4", [_set_frame(missing=True)] * 8)
    out = frameqa.check(video, _trace(8))
    assert not out["pass"]
    assert any("missing background" in example[1] for example in out["examples"])


@needs_ffmpeg
def test_frameqa_passes_a_framed_head_on_a_set(tmp_path):
    video = _mp4(tmp_path / "ok.mp4", [_set_frame()] * 8)
    out = frameqa.check(video, _trace(8))
    assert out["pass"], out["examples"]
