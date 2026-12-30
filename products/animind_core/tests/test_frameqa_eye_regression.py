"""The two defects seen in an Einstein monologue: an iris outside its socket, and a robot mouth.

The frames are the PNGs in ``fixtures/frameqa``, encoded the way a preview is and decoded by ``frameqa.check``.
Each defect has a broken sample that must fail and shares a good sample that must pass. No provider is called.

Redraw the fixtures with ``python -m products.animind_core.tests.test_frameqa_eye_regression``.
"""
from __future__ import annotations

import json
import shutil
import socket
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from products.animind_core import frameqa, qa

FIXTURES = Path(__file__).parent / "fixtures" / "frameqa"
SIZE = (240, 200)
FPS = 24
EYES = {"left": (84, 76), "right": (156, 76)}
IRIS_R = 8
IRIS_DROP = 17  # px the broken iris sits below its socket centre
MOUTH_BOX = [78, 122, 162, 166]
TALK = ["X", "B", "C", "D", "C", "B"] * 4
SHOWN_OPEN = {"C", "D"}

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def draw_face(*, mouth_open: bool, iris_drop: int = 0) -> Image.Image:
    """An Einstein-like face: brows, lash lines and a white moustache, the ink the eye check must ignore."""
    k = 4
    image = Image.new("RGB", (SIZE[0] * k, SIZE[1] * k), (58, 62, 70))
    draw = ImageDraw.Draw(image)

    def oval(cx: float, cy: float, rx: float, ry: float, **style) -> None:
        draw.ellipse([v * k for v in (cx - rx, cy - ry, cx + rx, cy + ry)], **style)

    oval(120, 100, 92, 96, fill=(228, 184, 156))
    for cx, cy in EYES.values():
        oval(cx, cy - 27, 25, 5, fill=(92, 72, 58))
        oval(cx, cy, 23, 11, fill=(240, 238, 232), outline=(70, 44, 36), width=k)
    for cx, cy in EYES.values():
        oval(cx, cy + iris_drop, IRIS_R, IRIS_R, fill=(58, 70, 62))
        oval(cx, cy + iris_drop, 4, 4, fill=(14, 14, 16))
    oval(120, 122, 34, 6, fill=(238, 236, 230))
    if mouth_open:
        oval(120, 144, 25, 10, fill=(48, 18, 20), outline=(150, 76, 78), width=2 * k)
    else:
        draw.line([v * k for v in (97, 144, 143, 144)], fill=(176, 104, 98), width=2 * k)
    return image.resize(SIZE, Image.LANCZOS)


def draw_socket() -> Image.Image:
    """The ``eye_socket`` layer of the same face: both openings in one mask."""
    mask = Image.new("L", SIZE, 0)
    for cx, cy in EYES.values():
        ImageDraw.Draw(mask).ellipse((cx - 23, cy - 11, cx + 23, cy + 11), fill=255)
    return mask


DRAWN = {
    "face_shut.png": lambda: draw_face(mouth_open=False),
    "face_open.png": lambda: draw_face(mouth_open=True),
    "iris_out_shut.png": lambda: draw_face(mouth_open=False, iris_drop=IRIS_DROP),
    "iris_out_open.png": lambda: draw_face(mouth_open=True, iris_drop=IRIS_DROP),
    "eye_socket.png": draw_socket,
}


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("frame QA must not open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)


def _frame(name: str) -> np.ndarray:
    with Image.open(FIXTURES / name) as image:
        return np.asarray(image.convert("RGB"))


def _sockets() -> dict[str, list[list[int]]]:
    """Outline of each opening, read from the socket mask."""
    with Image.open(FIXTURES / "eye_socket.png") as image:
        mask = (np.asarray(image.convert("L")) > frameqa.IRIS_ALPHA).astype(np.uint8)
    outlines, _tree = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ordered = sorted(outlines, key=lambda line: line[:, 0, 0].min())
    return {eye: line[:, 0, :].tolist() for eye, line in zip(("left", "right"), ordered, strict=True)}


def _video(path: Path, names: list[str]) -> Path:
    raw = b"".join(_frame(name).tobytes() for name in names)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE[0]}x{SIZE[1]}",
                    "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                    "-pix_fmt", "yuv420p", str(path)], input=raw, check=True, timeout=60)
    return path


def _trace(visemes: list[str], *, eyes: bool = True) -> dict:
    refs = {is_open: frameqa.measure(_frame(name), MOUTH_BOX)
            for is_open, name in ((True, "face_open.png"), (False, "face_shut.png"))}
    rows = [{"char": 0, "view": "front", "eye": eye, "socket": line, "irisR": IRIS_R}
            for eye, line in _sockets().items()]
    frames = [{"t": round(i / FPS, 3), "takes": 1, "blur": 0.0,
               "mouths": [{"char": 0, "v": v, "layers": 1, "view": "front", "box": MOUTH_BOX,
                           "ref": refs[v in SHOWN_OPEN]}],
               "faces": [{"char": 0, "blink": "open", "emotion": "neutro", "brows": [0, 0]}],
               **({"eyes": rows} if eyes else {})}
              for i, v in enumerate(visemes)]
    return {"fps": FPS, "size": list(SIZE), "frames": frames,
            "speech": [{"start": 0.0, "end": len(visemes) / FPS, "speaker": 0}]}


def _names(visemes: list[str], face: str = "face") -> list[str]:
    return [f"{face}_{'open' if v in SHOWN_OPEN else 'shut'}.png" for v in visemes]


def _text(faults: list) -> str:
    return " | ".join(message for _i, message in faults)


@pytest.mark.parametrize("name", sorted(DRAWN))
def test_committed_fixtures_are_what_the_generator_draws(name):
    with Image.open(FIXTURES / name) as image:
        saved = np.asarray(image).astype(int)
    drawn = np.asarray(DRAWN[name]()).astype(int)
    assert saved.shape == drawn.shape
    assert np.abs(saved - drawn).mean() < 0.5  # Pillow versions may round an edge pixel differently


@pytest.mark.parametrize("mouth", ["shut", "open"])
def test_measure_eye_separates_a_seated_iris_from_an_escaped_one(mouth):
    for outline in _sockets().values():
        seated = frameqa.measure_eye(_frame(f"face_{mouth}.png"), outline, IRIS_R)
        assert seated == {"out": 0.0, "irises": 1}
        escaped = frameqa.measure_eye(_frame(f"iris_out_{mouth}.png"), outline, IRIS_R)
        assert escaped["out"] > frameqa.IRIS_OUT_MAX


def test_an_escaped_iris_is_seen_beside_one_painted_into_the_plate():
    """The procedural Einstein keeps an iris in the eye plate, so the socket is not empty when the other escapes."""
    both = np.minimum(_frame("face_shut.png"), _frame("iris_out_shut.png"))
    found = frameqa.measure_eye(both, _sockets()["left"], IRIS_R)
    assert found["out"] > frameqa.IRIS_OUT_MAX


def test_an_open_eye_with_no_iris_is_a_fault_and_an_unreadable_one_is_not():
    outline = _sockets()["left"]
    blank = Image.fromarray(_frame("face_shut.png"))
    cx, cy = EYES["left"]
    ImageDraw.Draw(blank).ellipse((cx - 10, cy - 9, cx + 10, cy + 9), fill=(240, 238, 232))
    assert frameqa.measure_eye(np.asarray(blank), outline, IRIS_R) == {"out": 1.0, "irises": 0}
    black = np.zeros_like(_frame("face_shut.png"))
    assert frameqa.measure_eye(black, outline, IRIS_R) is None  # a fade to black
    assert frameqa.measure_eye(_frame("face_shut.png"), outline, 2.0) is None  # too small on the video
    off_frame = [[x - 80, y] for x, y in outline]
    assert frameqa.measure_eye(_frame("face_shut.png"), off_frame, IRIS_R) is None


@needs_ffmpeg
def test_good_sample_passes(tmp_path):
    out = frameqa.check(_video(tmp_path / "good.mp4", _names(TALK)), _trace(TALK))
    assert out["pass"], out["examples"]
    assert out["eyesMeasured"] == 2 * len(TALK)
    assert out["maxIrisOut"] == 0.0 and out["eyeFaults"] == []
    assert out["maxOpen"] >= frameqa.OPEN_MIN
    json.dumps(out)  # the render writes the report to frame_qa.json


@needs_ffmpeg
def test_iris_outside_the_socket_fails_and_the_mouth_checks_stay_silent(tmp_path):
    out = frameqa.check(_video(tmp_path / "iris.mp4", _names(TALK, "iris_out")), _trace(TALK))
    assert not out["pass"]
    assert out["badFrames"] == len(TALK)
    assert out["maxIrisOut"] > frameqa.IRIS_OUT_MAX
    assert "char 0 front left eye: iris outside the socket" in _text(out["eyeFaults"])
    assert "char 0 front right eye: iris outside the socket" in _text(out["eyeFaults"])
    assert "mouth" not in _text(out["examples"])


@needs_ffmpeg
def test_one_bad_frame_is_enough_and_is_named(tmp_path):
    names = _names(TALK)
    names[7] = names[7].replace("face", "iris_out")
    out = frameqa.check(_video(tmp_path / "one.mp4", names), _trace(TALK))
    assert not out["pass"]
    assert {i for i, _message in out["eyeFaults"]} == {7}


@needs_ffmpeg
def test_robot_mouth_that_never_opens_fails_and_the_eye_check_stays_silent(tmp_path):
    """The script asks for open visemes, but the video shows a shut mouth for the whole line."""
    out = frameqa.check(_video(tmp_path / "shut.mp4", ["face_shut.png"] * len(TALK)), _trace(TALK))
    assert not out["pass"]
    assert "mouth never opens while speaking" in _text(out["examples"])
    assert out["maxOpen"] < frameqa.OPEN_MIN
    assert out["eyeFaults"] == [] and out["eyesMeasured"] == 2 * len(TALK)


@needs_ffmpeg
def test_robot_mouth_frozen_on_one_shape_fails(tmp_path):
    still = ["D"] * len(TALK)
    out = frameqa.check(_video(tmp_path / "frozen.mp4", _names(still)), _trace(still))
    assert not out["pass"]
    assert "mouth frozen on D" in _text(out["examples"])
    assert out["eyeFaults"] == []


@needs_ffmpeg
def test_blinks_dissolves_and_blurred_frames_are_not_judged(tmp_path):
    trace = _trace(TALK)
    for i, frame in enumerate(trace["frames"]):
        if i % 3 == 0:
            frame["faces"][0]["blink"] = "half"
        elif i % 3 == 1:
            frame["blur"] = 1.5
        else:
            frame["takes"] = 2
    out = frameqa.check(_video(tmp_path / "skip.mp4", _names(TALK, "iris_out")), trace)
    assert out["eyesMeasured"] == 0 and out["eyeFaults"] == []


@needs_ffmpeg
def test_a_trace_without_eye_rows_keeps_the_old_verdict(tmp_path):
    out = frameqa.check(_video(tmp_path / "old.mp4", _names(TALK, "iris_out")), _trace(TALK, eyes=False))
    assert out["pass"], out["examples"]
    assert out["eyesMeasured"] == 0  # says that no eye was looked at


def test_logged_rig_geometry_is_checked_without_eye_rows():
    face = {"char": 0, "eyes": [{"lid": [60, 65, 108, 87], "iris": [84, 76]}, {"lid": [132, 65, 180, 87], "iris": [156, 76]}],
            "humanEyes": {"iris": [84, 76, 8], "sclera": [61, 65, 107, 87]}}
    assert frameqa.eye_geometry_check({"frames": [{"faces": [face]}]}) == ([], 0.0)
    sideways = {**face, "eyes": [face["eyes"][0], {"lid": [132, 65, 180, 87], "iris": [190, 76]}]}
    bad, worst = frameqa.eye_geometry_check({"frames": [{"faces": [face]}, {"faces": [sideways]}, {"faces": [sideways]}]})
    assert worst == 1.0
    assert [(i, message.split(":")[0]) for i, message in bad] == [(1, "char 0 eye 1")]
    human = {"char": 0, "humanEyes": {"iris": [106, 76, 8], "sclera": [61, 65, 107, 87]}}
    bad, worst = frameqa.eye_geometry_check({"frames": [{"faces": [human]}]})
    assert frameqa.IRIS_OUT_MAX < worst < 0.5 and len(bad) == 1


def test_rig_report_names_the_view_whose_iris_left_the_socket(tmp_path):
    from products.animind_core import stick

    skin = tmp_path / "stick"
    stick.build(skin, lambda path: path.name)
    good = qa.iris_socket_gate(skin)
    assert good["pass"] and set(good["views"]) == {"front", "left", "right"}
    spec = skin / "views" / "front" / "view.json"
    view = json.loads(spec.read_text(encoding="utf-8"))
    next(layer for layer in view["layers"] if layer["name"] == "iris")["y"] += 30
    spec.write_text(json.dumps(view), encoding="utf-8")
    moved = qa.iris_socket_gate(skin)
    assert not moved["pass"] and set(moved["bad"]) == {"front"}
    assert "irisSocket" not in qa.APPROVAL and qa.WEIGHTS["irisSocket"] == 0  # reported, never blocks or rescores
    assert qa.iris_socket_gate(tmp_path / "missing")["pass"] is True


if __name__ == "__main__":
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for filename, draw in DRAWN.items():
        draw().save(FIXTURES / filename, optimize=True)
        print(FIXTURES / filename)
