"""The isolated puppet uses a real front, both sides, and a head the voice cannot move."""
from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from products.animind_core import isolated, puppet_actor, rig

PACK = Path("/tmp/work/x_einstein_puppets_p26/assets/puppets/albert_einstein")


def _png(path: Path, size: tuple[int, int], fill: tuple[int, int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", size, fill).save(path)


def _view(folder: Path, *, mark: tuple[int, int, int], mouth_x: int) -> None:
    """A finished view. ``mark`` paints the head so a copied front cannot pass as its own."""
    folder.mkdir(parents=True, exist_ok=True)
    layers = []
    specs = (
        ("torso", 0, (40, 40, 44, 255), (20, 80), (80, 70)),
        ("head", 2, (*mark, 255), (30, 16), (70, 70)),
        ("eye_white", 3, (240, 240, 236, 255), (42, 36), (36, 12)),
        ("iris", 4, (92, 52, 28, 255), (54, 38), (10, 10)),
        ("eye_socket", 4, (240, 240, 236, 255), (42, 36), (36, 12)),
        ("eyes_half", 5, (210, 170, 140, 255), (42, 34), (36, 8)),
        ("eyes_closed", 6, (210, 170, 140, 255), (40, 34), (40, 10)),
        ("brow_left", 8, (70, 64, 58, 255), (40, 28), (16, 6)),
        ("brow_right", 8, (70, 64, 58, 255), (64, 28), (16, 6)),
    )
    for name, z, fill, xy, size in specs:
        _png(folder / f"{name}.png", size, fill)
        layers.append({"name": name, "url": f"{name}.png", "x": xy[0], "y": xy[1], "w": size[0], "h": size[1], "z": z})
    mouths = folder / "mouths"
    mouths.mkdir(exist_ok=True)
    visemes = {}
    for code in "XABCD":
        tall = 6 if code in "XA" else 14
        image = Image.new("RGBA", (22, 18), (0, 0, 0, 0))
        ImageDraw.Draw(image).ellipse((2, 18 - tall, 20, 16), fill=(40, 16, 18, 255))
        image.save(mouths / f"{code}.png")
        visemes[code] = {"url": f"mouths/{code}.png", "x": mouth_x, "y": 58, "w": 22, "h": 18, "z": 10}
    (folder / "view.json").write_text(json.dumps({
        "canvas": {"w": 120, "h": 160},
        "headPivot": [60, 78],
        "eyeRig": {"irises": [[48, 42], [72, 42]], "maxShift": [4, 2]},
        "layers": layers,
        "visemes": visemes,
    }), encoding="utf-8")


def _pack(root: Path) -> Path:
    skin = root / "hero"
    twin = root / "hero_front"
    _view(skin / "views" / "left", mark=(20, 180, 40), mouth_x=40)
    _view(skin / "views" / "right", mark=(40, 40, 180), mouth_x=58)
    _view(skin / "views" / "front", mark=(20, 180, 40), mouth_x=40)  # copy of left
    _view(twin / "views" / "front", mark=(200, 40, 40), mouth_x=49)
    return skin


def _wav(path: Path, seconds: float = 1.0) -> None:
    rate = 16000
    pcm = (np.sin(np.arange(int(rate * seconds)) * 0.04) * 8000).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())


def test_a_copied_front_is_replaced_by_the_real_front(tmp_path):
    skin = _pack(tmp_path)
    actor = puppet_actor.load(skin)
    assert actor is not None
    assert set(actor.views) == {"front", "left", "right"}
    assert actor.views["front"].folder == tmp_path / "hero_front" / "views" / "front"
    loaded = rig.load_view(skin, "front")
    front_head = next(layer for layer in loaded["layers"] if layer["name"] == "head")
    assert Path(front_head["url"]).parent == tmp_path / "hero_front" / "views" / "front"
    left = rig.load_view(skin, "left")
    left_head = next(layer for layer in left["layers"] if layer["name"] == "head")
    assert Path(left_head["url"]).read_bytes() != Path(front_head["url"]).read_bytes()


def test_the_master_is_at_least_1080_lines():
    assert isolated.H >= 1080
    assert (isolated.W, isolated.H) in {(1920, 1080), (1080, 1920)}


def test_a_mixed_face_fails_the_ghost_gate():
    front = np.full((80, 80, 3), 180, np.uint8)
    side = np.full((80, 80, 3), 180, np.uint8)
    front[16:36, 10:34] = (36, 28, 22)
    side[28:52, 40:68] = (36, 28, 22)
    mixed = ((front.astype(np.float32) + side.astype(np.float32)) * 0.5).astype(np.uint8)
    box = [0, 0, 80, 80]
    assert isolated.ghost_score(mixed, front, side, box)["ghost"]
    assert not isolated.ghost_score(front, front, side, box)["ghost"]


def test_doubled_face_strokes_fail_the_ghost_gate():
    """Both brows, eyes, or mustaches drawn opaque is a ghost even when it is not a half mix."""
    front = np.full((80, 80, 3), 180, np.uint8)
    side = np.full((80, 80, 3), 180, np.uint8)
    front[14:20, 8:36] = (36, 28, 22)
    front[28:40, 12:30] = (36, 28, 22)
    front[52:60, 16:40] = (36, 28, 22)
    side[22:28, 42:72] = (36, 28, 22)
    side[34:46, 46:68] = (36, 28, 22)
    side[58:66, 40:68] = (36, 28, 22)
    doubled = front.copy()
    doubled[side[:, :, 0] < 80] = side[side[:, :, 0] < 80]
    box = [0, 0, 80, 80]
    score = isolated.ghost_score(doubled, front, side, box)
    assert score["ghost"]
    assert score["ghostDoubled"]
    assert not isolated.ghost_score(front, front, side, box)["ghostDoubled"]
    held = {
        "view": "front", "speaking": False, "head": [0, 0, 80, 80], "defects": [],
        "lids": "closed", "turning": False, "blend": 0.0, "silhouetteIou": 0.99, "edgePx": 2.0, "ghost": False,
    }
    sequence = []
    for view in isolated.SEQUENCE:
        sequence.extend([{**held, "view": view} for _ in range(3)])
    sequence[4] = {**sequence[4], "defects": ["ghost"], "ghost": True, "turning": True}
    report = isolated.judge(sequence)
    assert not report["pass"]
    assert "ghost" in report["defects"]


def test_a_hard_view_cut_fails_the_silhouette_gate():
    held = {
        "view": "front", "speaking": False, "head": [10, 10, 40, 40], "defects": [],
        "lids": "closed", "turning": False, "blend": 0.0, "silhouetteIou": 0.99, "edgePx": 2.0,
    }
    cut = {
        **held, "view": "left", "turning": False, "silhouetteIou": 0.83, "edgePx": 47.0,
    }
    rows = [held, held, cut, {**cut, "silhouetteIou": 0.99, "edgePx": 2.0}]
    report = isolated.judge(rows)
    assert not report["pass"]
    assert "silhouette_jump" in report["defects"]
    assert "silhouette_iou" in report["defects"]


def test_a_turn_keeps_one_painting_and_a_short_blink(tmp_path):
    skin = _pack(tmp_path)
    actor = puppet_actor.load(skin)
    assert actor is not None
    script = [
        {"speaker": 0, "text": "a", "startMs": 0, "endMs": 1500, "view": "front", "emotion": "neutral"},
        {"speaker": 0, "text": "b", "startMs": 2700, "endMs": 4200, "view": "left", "emotion": "neutral"},
    ]
    performance = puppet_actor.Performance(actor, script, 0)
    at, _old, _new = performance.turns[0]
    swap_frame = int(round(at * 24))
    shut = [swap_frame]
    index = swap_frame - 1
    while performance.pose(index / 24, "X").lids != "open":
        shut.append(index)
        index -= 1
    index = swap_frame + 1
    while performance.pose(index / 24, "X").lids != "open":
        shut.append(index)
        index += 1
    shut.sort()
    for index in range(int((at - puppet_actor.MORPH_S) * 24), int((at + puppet_actor.MORPH_S) * 24) + 1):
        pose = performance.pose(index / 24, "X")
        if not pose.blend_to:
            continue
        painted, _info = actor.draw(pose, 1.0, (0.0, 0.0), (120, 160))
        outgoing, incoming = actor.turn_pair(pose, 1.0, (0.0, 0.0), (120, 160))
        shown = np.asarray(painted)
        mix = (outgoing.astype(np.float32) + incoming.astype(np.float32)) * 0.5
        err_one = min(
            float(np.mean(np.abs(shown.astype(np.float32) - outgoing.astype(np.float32)))),
            float(np.mean(np.abs(shown.astype(np.float32) - incoming.astype(np.float32)))),
        )
        err_mix = float(np.mean(np.abs(shown.astype(np.float32) - mix)))
        assert err_one < err_mix, (index, err_one, err_mix)
    assert 4 <= len(shut) <= 6, shut
    swap = performance.pose(at, "X")
    assert swap.lids == "closed"


def test_a_turning_frame_scores_the_ghost_gate(tmp_path):
    skin = _pack(tmp_path)
    audio = tmp_path / "line.wav"
    _wav(audio, 12.0)
    show = isolated.Isolated(skin, audio, cues=[{"t": 0.0, "v": "X"}])
    at, _old, _new = show.performance.turns[0]
    show.frame(at)
    assert "ghost" in show.frames[-1]
    assert show.frames[-1]["ghost"] is False


def test_the_approval_sequence_returns_to_front_between_the_sides():
    lines = isolated.script_for(20.0)
    assert [line["view"] for line in lines] == ["front", "left", "front", "right", "front"]
    assert lines[1]["startMs"] > lines[0]["endMs"]


def test_the_library_set_is_not_a_flat_card():
    plate = np.asarray(isolated.library())
    assert plate.shape == (isolated.H, isolated.W, 3)
    assert plate.std() > 12
    # Shelves on both sides, a darker board in the middle, a lighter floor.
    shelf = plate[int(isolated.H * 80 / 720), int(isolated.W * 40 / 1280)].mean()
    wall = plate[int(isolated.H * 80 / 720), int(isolated.W * 640 / 1280)].mean()
    floor = plate[int(isolated.H * 600 / 720), int(isolated.W * 640 / 1280)].mean()
    board = plate[int(isolated.H * 200 / 720), int(isolated.W * 40 / 1280)].mean()
    assert shelf < wall + 40
    assert floor > board


def test_talking_does_not_move_the_isolated_head(tmp_path):
    skin = _pack(tmp_path)
    audio = tmp_path / "line.wav"
    _wav(audio, 2.0)
    show = isolated.Isolated(skin, audio, cues=[{"t": 0.0, "v": "X"}, {"t": 0.4, "v": "D"}])
    quiet = show.frame(0.2)
    opened = show.frame(0.5)
    assert show.frames[0]["view"] == "front"
    assert show.frames[0]["head"] == show.frames[1]["head"]
    assert not np.array_equal(np.asarray(quiet), np.asarray(opened))


@pytest.mark.skipif(not (PACK / "views" / "left" / "view.json").is_file(), reason="validated pack is not on this machine")
def test_the_views_share_one_torso_width():
    actor = puppet_actor.load(PACK)
    assert actor is not None
    scale, origin = isolated.place(actor)
    widths = []
    for view in ("front", "left", "right"):
        pose = puppet_actor.Pose(view=view, lids="closed", viseme="X")
        puppet, _info = actor.draw(pose, scale, origin, (isolated.W, isolated.H))
        row = int(isolated.H * 520 / 720)
        xs = np.flatnonzero(np.asarray(puppet)[row, :, 3] > 32)
        widths.append(int(xs[-1] - xs[0] + 1))
    assert max(widths) - min(widths) <= 8, widths


@pytest.mark.skipif(not (PACK / "views" / "left" / "view.json").is_file(), reason="validated pack is not on this machine")
def test_a_view_change_walks_the_silhouette():
    actor = puppet_actor.load(PACK)
    assert actor is not None
    script = [
        {"speaker": 0, "text": "a", "startMs": 0, "endMs": 1500, "view": "front", "emotion": "neutral"},
        {"speaker": 0, "text": "b", "startMs": 2700, "endMs": 4200, "view": "left", "emotion": "neutral"},
    ]
    performance = puppet_actor.Performance(actor, script, 0)
    at, _old, _new = performance.turns[0]
    scale, origin = isolated.place(actor)
    background = isolated.library()
    previous = None
    worst_edge = 0.0
    worst_iou = 1.0
    steps = int(puppet_actor.MORPH_S * 2 * isolated.FPS) + 2
    start = at - puppet_actor.MORPH_S
    for index in range(steps):
        pose = performance.pose(start + index / isolated.FPS, "X")
        puppet, info = actor.draw(pose, scale, origin, (isolated.W, isolated.H))
        canvas = background.convert("RGBA")
        canvas.alpha_composite(puppet)
        mask = isolated.silhouette(canvas.convert("RGB"), background)
        step = isolated.swap_step(previous, mask, int(info["head"][3]))
        if previous is not None:
            worst_edge = max(worst_edge, step["edgePx"])
            worst_iou = min(worst_iou, step["silhouetteIou"])
        previous = mask
    assert worst_edge <= isolated.EDGE_PX, worst_edge
    assert worst_iou >= isolated.IOU_MIN, worst_iou
    # The turn slide must not be what drops the silhouette under the gate.
    peak = performance.pose(at, "X")
    assert abs(peak.turn) > 1.0 or abs(performance.pose(at - 1 / isolated.FPS, "X").turn) > 1.0


OLD_CLIP = Path("/tmp/work/einstein_7083f91.mp4")


@pytest.mark.skipif(
    not OLD_CLIP.is_file() or not (PACK / "views" / "left" / "view.json").is_file(),
    reason="the 7083f91 clip or the validated pack is not on this machine",
)
def test_the_7083f91_crossfade_fails_the_ghost_gate():
    """The approved-looking 7083f91 turn is a transparent double face. The gate has to catch it."""
    import subprocess

    actor = puppet_actor.load(PACK)
    assert actor is not None
    scale, origin = isolated.place(actor)
    background = isolated.library().convert("RGBA")

    def plate(view: str) -> tuple[np.ndarray, list[float]]:
        pose = puppet_actor.Pose(view=view, lids="closed", viseme="X")
        puppet, info = actor.draw(pose, scale, origin, (isolated.W, isolated.H))
        canvas = background.copy()
        canvas.alpha_composite(puppet)
        return np.asarray(canvas.convert("RGB")), info["head"]

    plates = {view: plate(view) for view in ("front", "left", "right")}

    def frame_at(index: int) -> np.ndarray:
        raw = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(OLD_CLIP),
            "-vf", f"select=eq(n\\,{index})", "-vsync", "0", "-frames:v", "1",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ])
        return np.frombuffer(raw, np.uint8).reshape(isolated.H, isolated.W, 3)

    ghosts = []
    for index, old, new in ((97, "front", "left"), (202, "left", "front"), (306, "front", "right"), (411, "right", "front")):
        head_a, head_b = plates[old][1], plates[new][1]
        box = [min(head_a[0], head_b[0]), min(head_a[1], head_b[1]), max(head_a[2], head_b[2]), max(head_a[3], head_b[3])]
        score = isolated.ghost_score(frame_at(index), plates[old][0], plates[new][0], box)
        ghosts.append(score["ghost"])
    assert all(ghosts), ghosts
    held = isolated.ghost_score(frame_at(40), plates["front"][0], plates["left"][0], plates["front"][1])
    assert not held["ghost"]


SMEAR_CLIP = Path("/tmp/work/einstein_11437a6.mp4")


@pytest.mark.skipif(
    not SMEAR_CLIP.is_file() or not (PACK / "views" / "left" / "view.json").is_file(),
    reason="the 11437a6 clip or the validated pack is not on this machine",
)
def test_the_11437a6_scanline_smear_fails_the_smear_gate():
    """The 11437a6 turn shears the hair into horizontal shelves. Held views stay clean."""
    import subprocess

    background = isolated.library()

    def frame_at(index: int) -> np.ndarray:
        raw = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(SMEAR_CLIP),
            "-vf", f"select=eq(n\\,{index})", "-vsync", "0", "-frames:v", "1",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ])
        return np.frombuffer(raw, np.uint8).reshape(isolated.H, isolated.W, 3)

    show = isolated.Isolated(PACK, Path("/tmp/work/voice.wav"), cues=[{"t": 0.0, "v": "X"}])
    smeared = []
    for index in range(97, 109):
        pose = show.performance.pose(index / isolated.FPS, "X")
        score = isolated.smear_score(frame_at(index), background, show._smear_sprites(pose))
        smeared.append(score["smear"])
    assert all(smeared), smeared
    for index in (40, 130, 250, 350, 450):
        assert not isolated.smear_score(frame_at(index), background)["smear"], index

    for index in (40, 97, 99, 102, 107, 130, 202, 306, 411):
        frame = np.asarray(show.frame(index / isolated.FPS))
        assert not show.frames[-1]["smear"], (index, show.frames[-1])
        assert frame.shape == (isolated.H, isolated.W, 3)


STAIN_CLIP = Path("/tmp/work/einstein_mesh/einstein_isolated.mp4")


@pytest.mark.skipif(not (PACK / "views" / "left" / "view.json").is_file(), reason="validated pack is not on this machine")
def test_the_erased_brow_stain_fails_the_brow_gate():
    """The pale patch beside a 3/4 brow is lighter than the forehead. The repaired views stay clean."""
    import subprocess

    from products.animind_core import brow_draw

    for view in ("left", "right"):
        folder = PACK / "views" / view
        doc = json.loads((folder / "view.json").read_text(encoding="utf-8"))
        layers = {layer["name"]: layer for layer in doc["layers"]}
        head = Image.open(folder / "head.png").convert("RGBA")
        hx, hy = int(layers["head"]["x"]), int(layers["head"]["y"])
        boxes = []
        for side in ("brow_left", "brow_right"):
            layer = layers[side]
            boxes.append((
                int(layer["x"]) - hx, int(layer["y"]) - hy,
                int(layer["x"]) - hx + int(layer["w"]), int(layer["y"]) - hy + int(layer["h"]),
            ))
        assert int(brow_draw.stain_mask(head, boxes).sum()) >= 40, view
        repaired = brow_draw.repair_stain(head, boxes)
        assert int(brow_draw.stain_mask(repaired, boxes).sum()) == 0, view

    show = isolated.Isolated(PACK, Path("/tmp/work/voice.wav"), cues=[{"t": 0.0, "v": "X"}])
    if STAIN_CLIP.is_file():
        def frame_at(index: int) -> np.ndarray:
            raw = subprocess.check_output([
                "ffmpeg", "-v", "error", "-i", str(STAIN_CLIP),
                "-vf", f"select=eq(n\\,{index})", "-vsync", "0", "-frames:v", "1",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ])
            return np.frombuffer(raw, np.uint8).reshape(isolated.H, isolated.W, 3)

        for index in (150, 350):
            pose = show.performance.pose(index / isolated.FPS, "X")
            boxes = isolated.brow_boxes(show.actor, pose, show.scale, show.origin)
            score = isolated.brow_stain_score(frame_at(index), boxes)
            assert score["browStain"], (index, score)
            assert score["browStainLum"] >= 6.0
    for index in (40, 150, 250, 350, 450):
        show.frame(index / isolated.FPS)
        assert not show.frames[-1]["browStain"], (index, show.frames[-1])


FRINGE_CLIP = Path("/tmp/work/einstein_mesh/einstein_isolated.mp4")


def test_loose_hair_crumbs_fail_the_fringe_gate():
    """A dark dash off the silhouette fails. The same dash is gone after the scrub, and skin stays."""
    from products.animind_core import brow_draw

    plate = np.zeros((isolated.H, isolated.W, 3), np.uint8)
    plate[:] = (32, 58, 46)
    frame = plate.copy()
    frame[360:700, 700:1100] = (176, 176, 170)
    frame[340:348, 1108:1124] = (36, 40, 38)
    score = isolated.hair_fringe_score(frame, plate)
    assert score["hairFringe"] and score["hairFringeCount"] == 1
    cleaned = brow_draw.scrub_fringe(frame, plate)
    assert not isolated.hair_fringe_score(cleaned, plate)["hairFringe"]
    assert np.array_equal(cleaned[340:348, 1108:1124], plate[340:348, 1108:1124])
    skin = plate.copy()
    skin[360:700, 700:1100] = (176, 176, 170)
    skin[420:428, 1108:1116] = (196, 150, 128)
    assert not isolated.hair_fringe_score(skin, plate)["hairFringe"]
    kept = brow_draw.scrub_fringe(skin, plate)
    assert np.array_equal(kept[420:428, 1108:1116], skin[420:428, 1108:1116])


@pytest.mark.skipif(
    not FRINGE_CLIP.is_file() or not (PACK / "views" / "left" / "view.json").is_file(),
    reason="the rejected clip or the validated pack is not on this machine",
)
def test_the_rejected_hair_fringe_fails_the_fringe_gate():
    """The 5b43e9e master still carries loose hair crumbs. The repaired frame does not."""
    import subprocess

    background = isolated.library()

    def frame_at(index: int) -> np.ndarray:
        raw = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(FRINGE_CLIP),
            "-vf", f"select=eq(n\\,{index})", "-vsync", "0", "-frames:v", "1",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ])
        return np.frombuffer(raw, np.uint8).reshape(isolated.H, isolated.W, 3)

    for index in (150, 202):
        score = isolated.hair_fringe_score(frame_at(index), background)
        assert score["hairFringe"], (index, score)

    show = isolated.Isolated(PACK, Path("/tmp/work/voice.wav"), cues=[{"t": 0.0, "v": "X"}])
    for index in (150, 202, 350, 411):
        show.frame(index / isolated.FPS)
        assert not show.frames[-1]["hairFringe"], (index, show.frames[-1])


@pytest.mark.skipif(not (PACK / "views" / "left" / "view.json").is_file(), reason="validated pack is not on this machine")
def test_a_turn_slides_the_face_then_settles():
    """Before the painting changes, the face slides toward the turn. After it, the new view settles."""
    actor = puppet_actor.load(PACK)
    assert actor is not None
    script = [
        {"speaker": 0, "text": "a", "startMs": 0, "endMs": 1500, "view": "front", "emotion": "neutral"},
        {"speaker": 0, "text": "b", "startMs": 2700, "endMs": 4200, "view": "left", "emotion": "neutral"},
    ]
    performance = puppet_actor.Performance(actor, script, 0)
    at, _old, new = performance.turns[0]
    swap = next(
        index for index in range(int(at * isolated.FPS) - 2, int(at * isolated.FPS) + 4)
        if performance.pose(index / isolated.FPS, "X").view == new
        and performance.pose((index - 1) / isolated.FPS, "X").view != new
    )
    peak = performance.pose(swap / isolated.FPS, "X")
    hx0, _y0, hx1, _y1 = actor.head_box(peak.view)
    share = abs(peak.turn) / max(1.0, hx1 - hx0)
    assert 0.04 <= share <= 0.06, share
    earlier = abs(performance.pose((swap - 6) / isolated.FPS, "X").turn)
    assert earlier < abs(peak.turn)
    before = abs(performance.pose((swap - 1) / isolated.FPS, "X").turn)
    assert before <= abs(peak.turn) + 1e-6
    settled = performance.pose((swap + 6) / isolated.FPS, "X")
    assert abs(settled.turn) < 0.15 * abs(peak.turn)
    overshoot = performance.pose((swap + 3) / isolated.FPS, "X")
    assert overshoot.turn * peak.turn < 0
    follows = [performance.pose(index / isolated.FPS, "X").follow for index in range(swap - 7, swap + 7)]
    steps = [abs(b - a) for a, b in zip(follows, follows[1:])]
    assert max(steps) <= 4.0, steps
    scale, origin = isolated.place(actor)
    slid, _info = actor.draw(peak, scale, origin, (isolated.W, isolated.H))
    still = puppet_actor.Pose(
        view=peak.view, lids=peak.lids, gaze=peak.gaze, viseme=peak.viseme,
        brows=peak.brows, rot=peak.rot, breath=peak.breath,
        blend_from=peak.blend_from, blend_to=peak.blend_to, blend=peak.blend,
    )
    held, _info = actor.draw(still, scale, origin, (isolated.W, isolated.H))
    changed = np.abs(np.asarray(slid).astype(int) - np.asarray(held).astype(int)).max(axis=2) > 18
    assert int(changed.sum()) > 800


def _edge_height(sprite: Image.Image, view: str, inset: float = 0.06) -> tuple[int, int]:
    """Ink height just inside the near edge and the far edge."""
    alpha = np.asarray(sprite.getchannel("A")) > 32
    ys, xs = np.where(alpha)
    assert xs.size, "mouth sprite has no ink"
    left, right = int(xs.min()), int(xs.max())
    span = right - left

    def tall(x: int) -> int:
        rows = np.flatnonzero(alpha[:, x])
        return 0 if rows.size == 0 else int(rows[-1] - rows[0] + 1)

    near_x = left + int(round(inset * span))
    far_x = right - int(round(inset * span))
    if view == "right":
        near_x, far_x = far_x, near_x
    return tall(near_x), tall(far_x)


def test_a_three_quarter_mouth_shortens_the_far_edge():
    """The far edge of a turned mouth is shorter than the near edge."""
    block = Image.new("RGBA", (80, 40), (0, 0, 0, 0))
    ImageDraw.Draw(block).rectangle((4, 4, 75, 35), fill=(48, 18, 16, 255))
    for view in ("left", "right"):
        near, far = _edge_height(puppet_actor._perspective_mouth(block, view), view)
        assert far <= near * 0.72, (view, near, far)
        assert far >= near * 0.45, (view, near, far)


@pytest.mark.skipif(not (PACK / "views" / "left" / "view.json").is_file(), reason="validated pack is not on this machine")
def test_three_quarter_mouths_keep_front_teeth_in_perspective():
    """A 3/4 mouth is the front drawing, about 0.8 as wide, with the lip and teeth still drawn."""
    actor = puppet_actor.load(PACK)
    assert actor is not None
    scale, origin = isolated.place(actor)
    front_width = {}
    for viseme in ("B", "D"):
        _image, info = actor.draw(puppet_actor.Pose(view="front", viseme=viseme), scale, origin, (isolated.W, isolated.H))
        front_width[viseme] = info["mouth"][2] - info["mouth"][0]
        teeth = np.asarray(actor.views["front"].mouths[viseme][0])
        assert int(((teeth[..., 3] > 32) & (teeth[..., :3].min(axis=2) > 170)).sum()) >= 40

    for view in ("left", "right"):
        for viseme in ("B", "D"):
            sprite = actor.views[view].mouths[viseme][0]
            pixels = np.asarray(sprite)
            light = (pixels[..., 3] > 32) & (pixels[..., :3].min(axis=2) > 170)
            assert int(light.sum()) >= 40, (view, viseme, int(light.sum()))
            _image, info = actor.draw(
                puppet_actor.Pose(view=view, viseme=viseme), scale, origin, (isolated.W, isolated.H),
            )
            ratio = (info["mouth"][2] - info["mouth"][0]) / front_width[viseme]
            assert 0.72 <= ratio <= 0.88, (view, viseme, ratio)
            # The open mouth sits on the lip line, below the mustache, instead of hiding under it.
            tall = 24 if viseme == "D" else 10
            assert info["mouth"][3] - info["mouth"][1] >= tall, (view, viseme, info["mouth"])


def _face_plate() -> tuple[np.ndarray, np.ndarray, dict[str, float], list[int]]:
    """A flat skin face on a dark set, with a mouth box under the eye line."""
    plate = np.zeros((isolated.H, isolated.W, 3), np.uint8)
    plate[:] = (32, 58, 46)
    frame = plate.copy()
    frame[280:700, 760:1160] = (196, 158, 128)
    face = {"eyeX": 960.0, "eyeY": 430.0, "chin": 650.0, "height": 220.0}
    mouth = [920, 560, 1000, 590]
    return frame, plate, face, mouth


def test_a_straight_face_seam_fails_seam_detect():
    """A long luminance step across the cheek fails. The same face without the step passes."""
    frame, plate, face, mouth = _face_plate()
    puppet = np.zeros((isolated.H, isolated.W, 4), np.uint8)
    puppet[280:700, 760:1160] = (196, 158, 128, 255)
    clean = isolated.seam_detect_score(frame, puppet, plate, face, mouth)
    assert not clean["seam"], clean
    seamed = frame.copy()
    seamed[500:504, 820:1100] = (150, 112, 88)
    failed = isolated.seam_detect_score(seamed, puppet, plate, face, mouth)
    assert failed["seam"], failed
    assert failed["seamStep"] >= 12.0


def test_a_blurred_mouth_fails_blur_patch():
    """Mouth skin softer than the cheek fails. Sharp mouth skin passes."""
    frame, plate, face, mouth = _face_plate()
    rng = np.random.default_rng(4)
    noise = rng.integers(-18, 19, size=frame.shape, dtype=np.int16)
    sharp = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    background = np.all(frame == plate, axis=2)
    sharp[background] = plate[background]
    passed = isolated.blur_patch_score(sharp, plate, face, mouth)
    assert passed["blurRatio"] is not None and passed["blurRatio"] >= isolated.BLUR_RATIO, passed
    assert not passed["blur"], passed
    soft = sharp.copy()
    soft[540:590, 900:1020] = cv2_blur(soft[540:590, 900:1020])
    failed = isolated.blur_patch_score(soft, plate, face, mouth)
    assert failed["blur"], failed
    assert failed["blurRatio"] < isolated.BLUR_RATIO


def cv2_blur(patch: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.GaussianBlur(patch, (0, 0), 3.0)


def test_a_changed_moustache_fails_head_preserved():
    """A pixel changed outside the mouth fails. The same change inside the mouth passes."""
    frame, plate, face, mouth = _face_plate()
    frame[500:540, 900:1020] = (214, 214, 208)
    bare = frame.copy()
    head = [760, 280, 1160, 700]
    same = isolated.head_preserved_score(frame, bare, face, mouth, head)
    assert not same["headChanged"], same
    inside = frame.copy()
    inside[mouth[1]:mouth[3], mouth[0]:mouth[2]] = (40, 16, 18)
    allowed = isolated.head_preserved_score(inside, bare, face, mouth, head)
    assert not allowed["headChanged"], allowed
    changed = frame.copy()
    changed[510:518, 940:980] = (40, 40, 40)
    failed = isolated.head_preserved_score(changed, bare, face, mouth, head)
    assert failed["headChanged"], failed
    assert failed["headChangedPx"] > 0


def test_a_pale_uncovered_brow_fails_the_ghost_gate():
    """A pale patch where a raised brow left the rest stroke fails. Matching forehead skin passes."""
    frame = np.zeros((isolated.H, isolated.W, 3), np.uint8)
    frame[:] = (32, 58, 46)
    frame[360:430, 840:1060] = (196, 158, 128)
    rest = [(860.0, 390.0, 930.0, 418.0), (970.0, 390.0, 1040.0, 418.0)]
    posed = [(860.0, 372.0, 930.0, 400.0), (970.0, 372.0, 1040.0, 400.0)]
    clean = isolated.brow_ghost_score(frame, rest, posed)
    assert not clean["browGhost"], clean
    stained = frame.copy()
    stained[404:418, 860:930] = (214, 186, 168)
    failed = isolated.brow_ghost_score(stained, rest, posed)
    assert failed["browGhost"], failed


def test_a_mouth_that_leaves_the_anchor_fails_mouth_attached():
    """The mouth centre stays on the view anchor within two pixels."""
    held = {"view": "left", "turning": False, "mouthAnchor": [870.0, 584.0]}
    same = {"view": "left", "turning": False, "mouthAnchor": [870.8, 584.4]}
    jumped = {"view": "left", "turning": False, "mouthAnchor": [870.0, 590.0]}
    assert not isolated.mouth_attached_score(held, same, "left")["mouthJump"]
    assert isolated.mouth_attached_score(held, jumped, "left")["mouthJump"]


def test_an_isolated_dark_speck_fails_alpha_specks():
    """A lone dark pixel off the silhouette fails. The clean plate passes."""
    plate = np.zeros((isolated.H, isolated.W, 3), np.uint8)
    plate[:] = (32, 58, 46)
    frame = plate.copy()
    frame[360:700, 700:1100] = (176, 176, 170)
    puppet = np.zeros((isolated.H, isolated.W, 4), np.uint8)
    puppet[360:700, 700:1100] = (176, 176, 170, 255)
    clean = isolated.alpha_specks_score(frame, plate, puppet)
    assert not clean["alphaSpecks"], clean
    dirty = frame.copy()
    dirty[340, 1112] = (18, 18, 16)
    failed = isolated.alpha_specks_score(dirty, plate, puppet)
    assert failed["alphaSpecks"], failed
    assert failed["alphaSpeckPx"] >= 1


def test_a_hard_view_cut_fails_turn_smoothness():
    """A slideshow swap with no slide, tilt, or settle fails the turn gate."""
    rows = []
    for index in range(20):
        turning = 6 <= index <= 12
        view = "left" if index >= 9 else "front"
        rows.append({
            "view": view,
            "turning": turning,
            "turn": 0.0,
            "tilt": 0.0,
            "follow": 0.0,
            "turnShare": 0.0,
            "faceJump": index == 9,
            "faceDeltaPx": 4000 if index == 9 else 20,
        })
    report = isolated.turn_smoothness_report(rows)
    assert report["turns"]
    assert not report["pass"], report


@pytest.mark.skipif(not (PACK / "views" / "left" / "view.json").is_file(), reason="validated pack is not on this machine")
def test_the_validated_front_is_not_the_left_view():
    actor = puppet_actor.load(PACK)
    assert actor is not None and set(actor.views) == {"front", "left", "right"}
    front = (actor.views["front"].folder / "head.png").read_bytes()
    left = (actor.views["left"].folder / "head.png").read_bytes()
    right = (actor.views["right"].folder / "head.png").read_bytes()
    assert front != left and front != right and left != right
