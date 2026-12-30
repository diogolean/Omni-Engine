"""Rebuild the approved Einstein charge from the head plates and the p82 front sprites.

Front mouths and closed eyes come from p82, registered on the approved front head.
Three-quarter mouths are the front set, mirrored on the right. That draft is not a drawn turn,
and the pack stays unready until those mouths are drawn. The suit is a flat stand-in.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import contract, paint, repair
from .pack import Pack, Sprite, View

CANVAS = (1080, 1920)
HEAD_WIDTH = 900  # the approved 1024 head, fitted to the tall canvas


def _rgba(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGBA")


def _eye_whites(image: Image.Image) -> list[tuple[float, float, int]]:
    """Pale eye almonds: similar size, same height. Hair highlights are larger and higher."""
    array = np.asarray(image)
    height, width = array.shape[:2]
    rgb, alpha = array[..., :3].astype(np.int16), array[..., 3]
    pale = (alpha >= 200) & (rgb.min(axis=2) > 210) & ((rgb.max(axis=2) - rgb.min(axis=2)) < 25)
    pale[: int(0.38 * height)] = False
    pale[int(0.68 * height) :] = False
    total, _labels, stats, centres = cv2.connectedComponentsWithStats(pale.astype(np.uint8), connectivity=8)
    blobs = []
    area = height * width
    for index in range(1, total):
        x, y, w, h, count = (int(v) for v in stats[index])
        if 0.0004 * area < count < 0.02 * area and w >= h and w < 0.2 * width:
            blobs.append((float(centres[index][0]), float(centres[index][1]), count))
    blobs.sort(key=lambda item: item[0])
    if len(blobs) < 2:
        return blobs
    best = None
    for i, left in enumerate(blobs):
        for right in blobs[i + 1 :]:
            if abs(left[1] - right[1]) > 0.04 * height:
                continue
            if not 0.45 < left[2] / max(1, right[2]) < 2.2:
                continue
            score = left[2] + right[2]
            if best is None or score > best[0]:
                best = (score, left, right)
    return [] if best is None else [best[1], best[2]]


def _p82_eyes(path: Path) -> list[tuple[float, float]]:
    image = _rgba(path)
    alpha = np.asarray(image)[..., 3] > 40
    ys, xs = np.nonzero(alpha)
    middle = (xs.min() + xs.max()) / 2
    found = []
    for side in (xs < middle, xs >= middle):
        found.append((float(xs[side].mean()), float(ys[side].mean())))
    return found


def _register(head: Image.Image, closed: Path) -> tuple[float, float, float]:
    """Scale and shift that put the p82 closed eyes on the head whites."""
    whites = _eye_whites(head)
    lids = _p82_eyes(closed)
    if len(whites) < 2 or len(lids) < 2:
        raise ValueError("charge registration needs two eye whites and two closed lids")
    scale = (whites[1][0] - whites[0][0]) / max(1.0, lids[1][0] - lids[0][0])
    head_mid = ((whites[0][0] + whites[1][0]) / 2, (whites[0][1] + whites[1][1]) / 2)
    lid_mid = ((lids[0][0] + lids[1][0]) / 2, (lids[0][1] + lids[1][1]) / 2)
    return scale, head_mid[0] - lid_mid[0] * scale, head_mid[1] - lid_mid[1] * scale


def _placed(image: Image.Image, scale: float, dx: float, dy: float, squeeze: float = 1.0, shift: float = 0.0) -> Sprite:
    width = max(1, round(image.width * scale * squeeze))
    height = max(1, round(image.height * scale))
    fitted = image.resize((width, height), Image.Resampling.LANCZOS)
    return Sprite(fitted, round(dx + shift), round(dy))


def _iris_pair(path: Path) -> Image.Image | None:
    """The open eyes with brown irises, from the lower half of the p82 eye sheet."""
    sheet = np.asarray(_rgba(path))
    lower = sheet[sheet.shape[0] // 2 :]
    rgb = lower[..., :3].astype(np.int16)
    brown = (rgb[..., 0] > 60) & (rgb[..., 0] < 160) & (rgb[..., 1] < 110) & (rgb[..., 2] < 90) & (rgb[..., 0] > rgb[..., 2] + 15)
    if brown.sum() < 40:
        return None
    canvas = np.zeros_like(lower)
    canvas[brown] = lower[brown]
    canvas[..., 3] = np.where(brown, 255, 0)
    return Image.fromarray(canvas, "RGBA")


def _torso(head: Sprite) -> Sprite:
    """A flat shoulder stand-in under the chin. Not the approved suit."""
    canvas = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
    box = head.box or (400, 200, 680, 700)
    chin = box[3]
    middle = (box[0] + box[2]) // 2
    draw_from = chin - 20
    pixels = canvas.load()
    for y in range(draw_from, CANVAS[1]):
        half = 90 + (y - draw_from) // 3
        for x in range(max(0, middle - half), min(CANVAS[0], middle + half)):
            pixels[x, y] = (92, 92, 96, 255)
    return paint.crop(np.asarray(canvas))


def _mirror_sprite(sprite: Sprite) -> Sprite:
    """Flip a front mouth and put it on the other side of the canvas."""
    flipped = ImageOps.mirror(sprite.image)
    return Sprite(flipped, CANVAS[0] - sprite.x - flipped.width, sprite.y)


def _view(name: str, head_path: Path, p82: Path, *, mouths: bool) -> View:
    source = _rgba(head_path)
    head_image = source.resize((HEAD_WIDTH, round(source.height * HEAD_WIDTH / source.width)), Image.Resampling.LANCZOS)
    scale, dx, dy = _register(head_image, p82 / "front_eyes_fechado.png")
    hx = (CANVAS[0] - head_image.width) // 2
    hy = 220
    head = Sprite(head_image, hx, hy)
    layers = {"head": head, "torso": _torso(head), "neck": Sprite(Image.new("RGBA", (2, 2)), 0, 0)}
    # Each view registers the front sprites on its own eye whites. A turn narrows the spacing.
    layers["eyes_closed"] = _placed(_rgba(p82 / "front_eyes_fechado.png"), scale, dx + hx, dy + hy)
    visemes = {}
    if mouths:
        for code in contract.VISEMES:
            visemes[code] = _placed(_rgba(p82 / f"front_mouth_smile_{code}.png"), scale, dx + hx, dy + hy)
        if name == "right":
            visemes = {code: _mirror_sprite(sprite) for code, sprite in visemes.items()}
    document = {
        "canvas": {"w": CANVAS[0], "h": CANVAS[1]},
        "mouthQA": {"mouthless": False, "charge": True, "frontDerived": name in ("left", "right")},
        "body": {"provisional": True},
    }
    return View(name, CANVAS, layers, visemes, {}, str(head_path), True, document)


def build(heads: Path, p82: Path) -> Pack:
    """Front from p82. Three-quarter mouths are the front set, mirrored on the right. Profile is absent."""
    heads, p82 = Path(heads), Path(p82)
    views = {
        "front": _view("front", heads / "head_front.png", p82, mouths=True),
        "left": _view("left", heads / "head_3q_left.png", p82, mouths=True),
        "right": _view("right", heads / "head_3q_right.png", p82, mouths=True),
    }
    return Pack(heads, "einstein_charge", True, views, "core")


def rebuild(heads: Path, p82: Path, out: Path) -> tuple[Pack, dict[str, list[str]]]:
    """Write the offline charge pack and the repairs that need no new drawing."""
    found = build(heads, p82)
    fixed, steps = repair.repair(found)
    out = Path(out)
    for name, view in fixed.views.items():
        repair.save_view(view, out / "views" / name)
    return fixed, steps


def paid_needs() -> list[dict[str, str | int]]:
    """What the offline rebuild cannot finish."""
    return [
        {"part": "three-quarter left mouths", "images": 10, "why": "p82 has front mouths only"},
        {"part": "three-quarter right mouths", "images": 10, "why": "p82 has front mouths only"},
        {"part": "profile head, eyes, mouths", "images": 12, "why": "no approved profile plate"},
        {"part": "body front, left, right", "images": 3, "why": "approved pack is heads only"},
        {"part": "half lids if the painted lids fail", "images": 3, "why": "p82 closed eyes are front only"},
    ]
