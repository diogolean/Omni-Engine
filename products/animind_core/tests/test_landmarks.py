"""Landmark detector: same pixels, same points. Photos download at runtime. Packs stay out of git."""
from __future__ import annotations

import os
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from products.animind_core.landmarks import (
    browAnchor,
    detect,
    draw_overlay,
    eyeAnchor,
    mouthAnchor,
    save_overlay,
)

CACHE = Path(os.environ.get("ANIMIND_LANDMARK_CACHE") or "outputs/animind/_tmp/landmarks")


def _artifact_dir() -> Path:
    override = os.environ.get("ANIMIND_LANDMARK_ARTIFACTS")
    if override:
        return Path(override)
    cloud = Path("/opt/cursor/artifacts")
    if cloud.is_dir() and os.access(cloud, os.W_OK):
        return cloud / "landmarks"
    return CACHE / "overlays"
UA = "OmniEngineLandmarkTest/1.0 (https://github.com/diogolean/Omni-Engine)"

PHOTOS = {
    "front": (
        "https://commons.wikimedia.org/wiki/Special:FilePath/Albert_Einstein_Head.jpg?width=800",
        "front",
    ),
    "three_quarter": (
        "https://commons.wikimedia.org/wiki/Special:FilePath/Tesla_circa_1890.jpeg?width=800",
        "three_quarter_left",
    ),
    "profile": (
        "https://commons.wikimedia.org/wiki/Special:FilePath/James_Clerk_Maxwell_profile.jpg?width=800",
        "profile",
    ),
}


def _portrait(turn: str = "front") -> Image.Image:
    image = Image.new("RGBA", (320, 400), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    shift = {"front": 0, "three_quarter_left": -18, "three_quarter_right": 18, "profile": -36}[turn]
    draw.ellipse((50 + shift, 30, 270 + shift, 350), fill=(232, 186, 156, 255))
    eye_y = 150
    if turn != "profile":
        for cx in (120 + shift, 200 + shift):
            draw.ellipse((cx - 22, eye_y - 12, cx + 22, eye_y + 12), fill=(248, 246, 242, 255))
            draw.ellipse((cx - 7, eye_y - 7, cx + 7, eye_y + 7), fill=(24, 18, 16, 255))
            draw.arc((cx - 24, eye_y - 28, cx + 24, eye_y - 8), 200, 340, fill=(40, 28, 22, 255), width=4)
        draw.polygon([(160 + shift, 175), (150 + shift, 220), (170 + shift, 220)], fill=(210, 160, 140, 255))
        draw.arc((130 + shift, 250, 190 + shift, 280), 20, 160, fill=(140, 70, 70, 255), width=3)
    else:
        draw.ellipse((168, eye_y - 10, 198, eye_y + 10), fill=(248, 246, 242, 255))
        draw.ellipse((178, eye_y - 6, 190, eye_y + 6), fill=(24, 18, 16, 255))
        draw.polygon([(200, 190), (232, 210), (198, 222)], fill=(210, 160, 140, 255))
        draw.line((200, 255, 214, 262), fill=(140, 70, 70, 255), width=3)
    return image


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1000:
        return dest
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 — Wikimedia Commons
        dest.write_bytes(response.read())
    return dest


def _handoff() -> Path | None:
    for key in ("ANIMIND_PUPPETS_DIR", "HANDOFF_DIR"):
        value = os.environ.get(key)
        if value and Path(value).exists():
            return Path(value)
    store = Path("/cursor/stores/bot/handoff")
    return store if store.is_dir() else None


def _extract_head(archive: Path, member: str, dest: Path) -> Path | None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        return dest
    if not archive.is_file():
        return None
    with tarfile.open(archive, "r:*") as tar:
        try:
            source = tar.extractfile(member)
        except KeyError:
            return None
        if source is None:
            return None
        dest.write_bytes(source.read())
    return dest


def _plate_paths() -> dict[str, tuple[Path, str]]:
    fixtures = Path(__file__).resolve().parent / "fixtures" / "landmarks"
    views = {
        "newton_front": "front",
        "newton_left": "three_quarter_left",
        "newton_right": "three_quarter_right",
        "newton_profile": "profile",
        "einstein_front": "front",
        "einstein_left": "three_quarter_left",
        "einstein_right": "three_quarter_right",
        "charge_front": "front",
        "charge_left": "three_quarter_left",
        "charge_right": "three_quarter_right",
    }
    if all((fixtures / f"{name}.png").is_file() for name in views):
        return {name: (fixtures / f"{name}.png", view) for name, view in views.items()}
    root = _handoff()
    if root is None:
        return {}
    cache = CACHE / "plates"
    wanted = {
        "newton_front": (root / "newton_puppets_p26.tar.gz", "assets/puppets/isaac_newton_front/views/front/head.png", "front"),
        "newton_left": (root / "newton_puppets_p26.tar.gz", "assets/puppets/isaac_newton/views/left/head.png", "three_quarter_left"),
        "newton_right": (root / "newton_puppets_p26.tar.gz", "assets/puppets/isaac_newton/views/right/head.png", "three_quarter_right"),
        "newton_profile": (root / "newton_puppets_p26.tar.gz", "assets/puppets/isaac_newton_profile/views/left/head.png", "profile"),
        "einstein_front": (root / "einstein_puppets_p26.tar.gz", "assets/puppets/albert_einstein_front/views/front/head.png", "front"),
        "einstein_left": (root / "einstein_puppets_p26.tar.gz", "assets/puppets/albert_einstein/views/left/head.png", "three_quarter_left"),
        "einstein_right": (root / "einstein_puppets_p26.tar.gz", "assets/puppets/albert_einstein/views/right/head.png", "three_quarter_right"),
        "charge_front": (root / "einstein_charge_v1_approved_2026-11-03.tar.gz", "einstein_v1/head_front.png", "front"),
        "charge_left": (root / "einstein_charge_v1_approved_2026-11-03.tar.gz", "einstein_v1/head_3q_left.png", "three_quarter_left"),
        "charge_right": (root / "einstein_charge_v1_approved_2026-11-03.tar.gz", "einstein_v1/head_3q_right.png", "three_quarter_right"),
    }
    found = {}
    for name, (archive, member, view) in wanted.items():
        path = _extract_head(archive, member, cache / f"{name}.png")
        if path is not None:
            found[name] = (path, view)
    return found


def _assert_geometry(marks, view: str) -> None:
    assert marks.view == view
    assert marks.mouth_center.y > marks.nose_tip.y - 1
    assert marks.chin.y > marks.nose_tip.y
    eye_y = min(marks.left_eye.center.y, marks.right_eye.center.y)
    assert eye_y < marks.nose_tip.y + 8
    if view != "profile":
        assert marks.left_eye.center.x < marks.right_eye.center.x
    else:
        eye = marks.left_eye if marks.left_eye.visible else marks.right_eye
        assert abs(eye.center.x - marks.nose_tip.x) < 0.42 * marks.width
    mouth = mouthAnchor(marks)
    eyes = eyeAnchor(marks)
    brows = browAnchor(marks)
    assert set(mouth) >= {"seat", "center", "nose", "chin", "left", "right"}
    assert "pupil" in eyes["left"] and "contour" in eyes["right"]
    assert "contour" in brows["left"]


@pytest.mark.parametrize("view", ["front", "three_quarter_left", "three_quarter_right", "profile", "left", "right"])
def test_detect_is_deterministic_on_a_drawn_face(view):
    image = _portrait("three_quarter_left" if view == "left" else "three_quarter_right" if view == "right" else view)
    first = detect(image, view)
    second = detect(np.asarray(image), view)
    assert first.to_dict() == second.to_dict()
    canon = {"left": "three_quarter_left", "right": "three_quarter_right"}.get(view, view)
    _assert_geometry(first, canon)


def test_anchors_accept_an_image_or_a_record():
    image = _portrait("front")
    marks = detect(image, "front")
    assert mouthAnchor(marks)["seat"] == mouthAnchor(image, "front")["seat"]
    overlay = draw_overlay(image, marks)
    assert overlay.size == image.size


def test_public_domain_photos_and_overlays():
    pytest.importorskip("cv2")
    artifacts = _artifact_dir()
    artifacts.mkdir(parents=True, exist_ok=True)
    fixtures = Path(__file__).resolve().parent / "fixtures" / "landmarks"
    for name, (url, view) in PHOTOS.items():
        local = fixtures / f"{name}.jpg"
        path = local if local.is_file() else _download(url, CACHE / "photos" / f"{name}.jpg")
        image = Image.open(path).convert("RGBA")
        marks = detect(image, view)
        _assert_geometry(marks, view)
        save_overlay(image, marks, artifacts / f"photo_{name}.png")
        again = detect(image, view)
        assert marks.to_dict() == again.to_dict()


def test_character_plates_and_overlays():
    plates = _plate_paths()
    if not plates:
        pytest.skip("puppet archives are not on this machine")
    artifacts = _artifact_dir()
    artifacts.mkdir(parents=True, exist_ok=True)
    for name, (path, view) in plates.items():
        image = Image.open(path).convert("RGBA")
        marks = detect(image, view)
        _assert_geometry(marks, view)
        save_overlay(image, marks, artifacts / f"{name}.png")
