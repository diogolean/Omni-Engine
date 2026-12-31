
"""Hermetic tests for the one-pass Animind character matrix engine."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from products.animind_core.engine_v2 import gates_v2, matrix_build, mouth_place, mouth_synth
from products.animind_core.matrix import pack as pk

ROOT = Path(__file__).resolve().parents[1]


def make_plate(mustache: bool = False) -> Image.Image:
    rng = np.random.default_rng(7)
    h, w = 1344, 768
    img = np.zeros((h, w, 4), np.uint8)
    skin = (224, 172, 132, 255)
    ink = (66, 42, 32, 255)
    cv2.ellipse(img, (384, 490), (210, 270), 0, 0, 360, skin, -1, cv2.LINE_AA)
    cv2.ellipse(img, (384, 300), (208, 90), 0, 180, 360, ink, -1, cv2.LINE_AA)
    cv2.ellipse(img, (384, 490), (210, 270), 0, 0, 360, ink, 4, cv2.LINE_AA)
    for x in (308, 460):
        cv2.line(img, (x - 40, 432), (x + 40, 430), ink, 9, cv2.LINE_AA)
        cv2.ellipse(img, (x, 480), (40, 20), 0, 0, 360, (245, 240, 230, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (x, 480), 13, (55, 40, 30, 255), -1, cv2.LINE_AA)
        cv2.ellipse(img, (x, 480), (40, 20), 0, 0, 360, ink, 3, cv2.LINE_AA)
    cv2.line(img, (384, 490), (374, 560), (155, 105, 80, 255), 5, cv2.LINE_AA)
    cv2.ellipse(img, (384, 562), (25, 10), 0, 0, 180, ink, 4, cv2.LINE_AA)
    if mustache:
        cv2.ellipse(img, (348, 604), (43, 17), -8, 0, 360, ink, -1, cv2.LINE_AA)
        cv2.ellipse(img, (420, 604), (43, 17), 8, 0, 360, ink, -1, cv2.LINE_AA)
    noise = rng.normal(0, 3, (h, w, 1))
    mask = img[..., 3] > 0
    rgb = np.clip(img[..., :3].astype(np.float32) + noise, 0, 255).astype(np.uint8)
    img[mask, :3] = rgb[mask]
    return Image.fromarray(img)


@pytest.fixture(scope="module")
def rendered():
    plate = make_plate()
    space = mouth_place.find_mouth_space(plate, "front")
    mouths = mouth_synth.synth_mouth_set(plate, space=space)
    result = mouth_place.place(plate, "front", mouths["X"], space=space)
    return plate, space, mouths, result


def test_view_aliases():
    assert mouth_place.normalize_view("left") == "three_quarter_left"
    assert mouth_place.normalize_view("34right") == "three_quarter_right"
    with pytest.raises(ValueError):
        mouth_place.normalize_view("back")


def test_mouth_space_is_free_and_centered(rendered):
    plate, space, _, _ = rendered
    assert mouth_place.find_mouth_space(plate, "front") == space
    assert abs(space.center[0] - 384) <= 0.03 * space.face_width
    assert space.nose_pos[1] < space.center[1] < space.chin_pos[1]
    x0, y0, x1, y1 = space.free_bbox
    assert x0 <= space.center[0] <= x1
    assert y0 <= space.center[1] <= y1


def test_synthesis_is_deterministic_and_transparent(rendered):
    plate, space, mouths, _ = rendered
    assert set(mouths) == set("ABCDEFGHX") | {"happy", "sad", "angry", "surprised", "thoughtful", "smug"}
    again = mouth_synth.synth_mouth_set(plate, space=space, names=("X", "D"))
    for name, sprite in mouths.items():
        arr = np.asarray(sprite)
        assert sprite.mode == "RGBA", name
        assert (arr[..., 3] > 128).any(), name
        border = np.concatenate([arr[0, :, 3], arr[-1, :, 3], arr[:, 0, 3], arr[:, -1, 3]])
        assert not (border >= 32).any(), name
    for name in again:
        np.testing.assert_array_equal(np.asarray(again[name]), np.asarray(mouths[name]))

    def corner_minus_center(sprite):
        alpha = np.asarray(sprite)[..., 3] >= 128
        cols = np.flatnonzero(alpha.any(axis=0))
        width = cols[-1] - cols[0]

        def mid(c):
            return float(np.flatnonzero(alpha[:, int(round(c))]).mean())

        left = mid(cols[0] + 0.1 * width)
        right = mid(cols[-1] - 0.1 * width)
        center = mid(cols[0] + 0.5 * width)
        return (left + right) / 2 - center

    assert corner_minus_center(mouths["happy"]) < 0
    assert corner_minus_center(mouths["sad"]) > 0


@pytest.mark.parametrize("name", ["X", "D", "sad", "happy"])
def test_place_mouth_passes_core_gates(rendered, name):
    plate, space, mouths, _ = rendered
    before = np.asarray(plate).copy()
    result = mouth_place.place(plate, "front", mouths[name], space=space)
    assert result.image.size == plate.size
    np.testing.assert_array_equal(np.asarray(plate), before)
    for gate in ("seam_detect", "blur_patch", "double_mouth", "mouth_centered",
                 "mouth_width_ratio", "patch_box_detect", "occluder_order", "framing"):
        assert result.gates[gate].passed, (gate, result.gates[gate])
    assert np.any(np.asarray(result.image) != before)
    np.testing.assert_array_equal(np.asarray(result.image)[:450], before[:450])


def test_mustache_remains_above_mouth():
    plate = make_plate(mustache=True)
    space = mouth_place.find_mouth_space(plate, "front")
    mouth = mouth_synth.synth_mouth_set(plate, space=space, names=("D",))["D"]
    result = mouth_place.place(plate, "front", mouth, space=space)
    assert space.has_mustache
    assert result.gates["occluder_order"].passed, result.gates["occluder_order"]
    x0, y0, x1, y1 = result.placed_bbox
    assert space.mustache_bottom_y is not None
    modified = np.asarray(result.image.convert("RGBA")).copy()
    original = np.asarray(plate)
    overlap = slice(y0, min(y1, int(space.mustache_bottom_y + 1)))
    dark = original[overlap, x0:x1, 0] < 140
    assert dark.any()
    np.testing.assert_array_equal(modified[overlap, x0:x1][dark, :3], original[overlap, x0:x1][dark, :3])
    modified[overlap, x0:x1][dark, :3] = (255, 0, 255)
    bad = mouth_place.evaluate_gates(modified, space, result.placed_bbox, orig_plate=plate)
    assert not bad["occluder_order"].passed


def test_gates_reject_position_and_size_errors(rendered):
    plate, space, _, result = rendered
    x0, y0, x1, y1 = result.placed_bbox
    shift = int(0.10 * space.face_width)
    off = mouth_place.evaluate_gates(result.image, space, (x0 + shift, y0, x1 + shift, y1), orig_plate=plate)
    assert not off["mouth_centered"].passed
    cx = int(space.center[0])
    tiny = mouth_place.evaluate_gates(result.image, space, (cx - 10, y0, cx + 10, y1), orig_plate=plate)
    assert not tiny["mouth_width_ratio"].passed
    hard_sprite = np.full((20, 40, 4), 255, np.uint8)
    box = mouth_place.evaluate_gates(
        result.image, space, result.placed_bbox, orig_plate=plate,
        sprite_rgba=hard_sprite, sprite_origin=(x0, y0),
    )
    assert not box["patch_box_detect"].passed


def test_gates_reject_seam_duplicate_and_crop(rendered):
    plate, space, _, result = rendered
    arr = np.asarray(result.image.convert("RGBA")).copy()

    seam = arr.copy()
    seam[380:, :, :3] = np.clip(seam[380:, :, :3].astype(int) - 35, 0, 255).astype(np.uint8)
    assert not mouth_place.evaluate_gates(seam, space, result.placed_bbox, orig_plate=plate)["seam_detect"].passed

    duplicate = arr.copy()
    mx, my = map(int, space.center)
    cv2.line(duplicate, (mx - 50, my - 30), (mx + 50, my - 30), (40, 25, 20, 255), 5)
    assert not mouth_place.evaluate_gates(
        duplicate, space, result.placed_bbox, orig_plate=plate
    )["double_mouth"].passed

    cropped = plate.crop((100, 300, 700, 1344))
    gates = mouth_place.evaluate_gates(result.image, space, result.placed_bbox, orig_plate=plate, raw_plate=cropped)
    assert not gates["framing"].passed


def test_empty_mouth_is_rejected(rendered):
    plate, space, _, _ = rendered
    with pytest.raises(ValueError, match="no visible pixels"):
        mouth_place.place(plate, "front", Image.new("RGBA", (32, 32)), space=space)


@pytest.fixture(scope="module")
def built_view(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("engine_v2")
    plate = tmp / "plate.png"
    make_plate().save(plate)
    out = tmp / "pack"
    view_dir = out / "views" / "front"
    doc, backend = matrix_build.build_view_layers(plate, "front", view_dir, None)
    (out / "character.json").write_text(json.dumps({"name": "synthetic", "eyesTrack": True}), encoding="utf-8")
    return out, doc, backend


def test_matrix_builds_complete_view(built_view):
    out, doc, backend = built_view
    assert backend == "mouth_synth"
    view = pk.load_view(out / "views" / "front", "front")
    assert view is not None
    assert set("ABCDEFGHX") <= set(doc["visemes"])
    assert {"neutral", "happy", "sad", "angry", "surprised"} <= set(doc["expressions"])
    assert view.layer("head") is not None
    centers = {
        (round(s.x + s.image.width / 2), round(s.y + s.image.height / 2))
        for s in view.expressions.values()
    }
    assert len(centers) == 1

    pack = pk.load(out, eyes_track=True)
    report = gates_v2.evaluate_pack(pack)
    names = {c["gate"] for c in report["checks"]}
    assert {"brow_ghost", "eye_fidelity", "mouth_halo", "double_mouth"} <= names
    assert report["total"] == len([
        c for c in report["checks"]
        if c["view"] != "profile" and c["gate"] not in ("views_complete", "completeness")
    ])
    assert gates_v2.brow_ghost(view).passed, gates_v2.brow_ghost(view)


def test_pack_gates_detect_remaining_brow_and_missing_eye_reference(built_view, tmp_path):
    out, _, _ = built_view
    folder = out / "views" / "front"
    view = pk.load_view(folder, "front")
    missing = gates_v2.eye_fidelity(view, tmp_path)
    assert not missing.passed
    assert "missing" in missing.note

    arr = np.asarray(view.head_canvas).copy()
    foot = np.zeros(arr.shape[:2], bool)
    for side in ("left", "right"):
        foot |= view.layer(f"brow_{side}").mask(view.size, 80)
    assert foot.any()
    arr[foot & (arr[..., 3] >= 245), :3] = (30, 20, 15)
    layers = dict(view.layers)
    layers["head"] = pk.Sprite(Image.fromarray(arr), 0, 0)
    bad = pk.View(
        name=view.name, size=view.size, layers=layers, visemes=view.visemes,
        expressions=view.expressions, source=view.source, eyes_track=view.eyes_track,
        document=view.document,
    )
    assert not gates_v2.brow_ghost(bad).passed


def test_missing_fallback_source_fails_clearly(rendered, monkeypatch):
    plate, space, _, _ = rendered
    monkeypatch.setattr(matrix_build, "_ms", None)
    with pytest.raises(RuntimeError, match="--mouth-source"):
        matrix_build.generate_mouth_sprites(plate, "front", space, None, np.array([224, 172, 132]))


def test_benchmark_requires_fixture_manifest(tmp_path):
    with pytest.raises(SystemExit) as exc:
        mouth_place.main(["--benchmark", str(tmp_path)])
    assert exc.value.code == 2


@pytest.mark.parametrize("direct", [False, True])
def test_cli_help(direct, tmp_path):
    entry = (
        [str(ROOT / "products/animind_core/engine_v2/matrix_build.py")]
        if direct else ["-m", "products.animind_core.engine_v2.matrix_build"]
    )
    proc = subprocess.run(
        [sys.executable, "-B", *entry, "--help"],
        cwd=tmp_path if direct else ROOT,
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    for option in ("--name", "--front", "--left", "--right", "--out", "--mouth-source"):
        assert option in proc.stdout
