"""Fix what a pack can fix from its own pixels. Every step is free and works on a copy."""
from __future__ import annotations

import copy
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import contract, gates, paint
from .pack import Pack, Sprite, View

LIMITS = contract.LIMITS
MOUTH_ALONG = 0.64


def changed(view: View, *, layers: dict[str, Sprite] | None = None, visemes: dict[str, Sprite] | None = None,
            expressions: dict[str, Sprite] | None = None, document: dict[str, Any] | None = None) -> View:
    """A copy with parts replaced. Measurements are taken again."""
    return replace(
        view, layers={**view.layers, **(layers or {})}, visemes={**view.visemes, **(visemes or {})},
        expressions={**view.expressions, **(expressions or {})}, document=document or copy.deepcopy(view.document),
    )


def _head(view: View, canvas: np.ndarray) -> Sprite:
    old = view.layer("head")
    box = (old.x, old.y, old.x + old.image.width, old.y + old.image.height)
    drawn = np.nonzero(canvas[..., 3] >= 8)
    if drawn[0].size:
        box = (
            min(box[0], int(drawn[1].min())), min(box[1], int(drawn[0].min())),
            max(box[2], int(drawn[1].max()) + 1), max(box[3], int(drawn[0].max()) + 1),
        )
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(view.size[0], box[2]), min(view.size[1], box[3])
    return Sprite(Image.fromarray(canvas[y0:y1, x0:x1].copy(), "RGBA"), x0, y0)


def _tone(view: View) -> tuple[int, int, int]:
    """Lit skin, or the casing around the eyes of a robot."""
    tone = gates.skin_tone(view)
    if tone is not None:
        return tuple(int(v) for v in paint.rgb(tone.reshape(1, 1, 3))[0, 0])
    face = view.face
    x0, y0, x1, y1 = face.eyes[0]
    pad = max(4, (y1 - y0) // 2)
    near = view.head_canvas[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad].reshape(-1, 4)
    near = near[near[:, 3] >= 250][:, :3]
    return tuple(int(v) for v in np.percentile(near, 60, axis=0)) if len(near) else (150, 150, 155)


def _ink(view: View) -> tuple[int, int, int]:
    """The dark outline colour this character is drawn with."""
    pixels = view.head_canvas[view.head_canvas[..., 3] >= 250][:, :3]
    dark = pixels[pixels.sum(axis=1) < 200]
    return tuple(int(v) for v in np.median(dark, axis=0)) if len(dark) > 50 else paint.INK_COLOUR


# ------------------------------------------------------------------ mouth

def _premultiply(image: Image.Image) -> Image.Image:
    """RGB times alpha, so a later resample does not fringe the edge."""
    array = np.asarray(image.convert("RGBA")).astype(np.float32)
    alpha = array[..., 3:4] / 255.0
    array[..., :3] *= alpha
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), "RGBA")


def _unpremultiply(image: Image.Image) -> Image.Image:
    array = np.asarray(image.convert("RGBA")).astype(np.float32)
    alpha = array[..., 3:4] / 255.0
    array[..., :3] = np.divide(array[..., :3], np.maximum(alpha, 1e-6))
    array[..., :3][alpha[..., 0] < 1e-3] = 0
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), "RGBA")


def _resample(image: Image.Image, size: tuple[int, int] | None = None, turn: float = 0.0) -> Image.Image:
    """Scale or turn with premultiplied alpha. Shrink uses area, otherwise Lanczos."""
    work = _premultiply(image)
    if size is not None and size != work.size:
        shrink = size[0] < work.width or size[1] < work.height
        work = work.resize(size, Image.Resampling.BOX if shrink else Image.Resampling.LANCZOS)
    if turn:
        # PIL rotate has no Lanczos. Warp the premultiplied pixels instead.
        array = np.asarray(work)
        height, width = array.shape[:2]
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), turn, 1.0)
        cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
        out_w = int(height * sin + width * cos) + 1
        out_h = int(height * cos + width * sin) + 1
        matrix[0, 2] += out_w / 2 - width / 2
        matrix[1, 2] += out_h / 2 - height / 2
        turned = cv2.warpAffine(array, matrix, (out_w, out_h), flags=cv2.INTER_LANCZOS4, borderValue=(0, 0, 0, 0))
        work = Image.fromarray(turned, "RGBA")
    return _unpremultiply(work)


def _scaled(sprite: Sprite, kx: float, ky: float, turn: float = 0.0, flip: bool = False) -> Sprite:
    """Resize the drawn part about its own centre."""
    box = sprite.box
    part = sprite.image.crop((box[0] - sprite.x, box[1] - sprite.y, box[2] - sprite.x, box[3] - sprite.y))
    if flip:
        part = ImageOps.flip(part)
    size = (max(1, round(part.width * kx)), max(1, round(part.height * ky)))
    part = _resample(part, size, turn)
    return Sprite(part, round((box[0] + box[2]) / 2 - part.width / 2), round((box[1] + box[3]) / 2 - part.height / 2))


def one_canvas(sprites: dict[str, Sprite]) -> dict[str, Sprite]:
    """The same canvas and anchor for a mouth set, each shape where it was drawn."""
    boxes = [s.box for s in sprites.values() if s.drawn]
    if not boxes:
        return sprites
    x0, y0 = min(b[0] for b in boxes) - 2, min(b[1] for b in boxes) - 2
    x1, y1 = max(b[2] for b in boxes) + 2, max(b[3] for b in boxes) + 2
    found = {}
    for name, sprite in sprites.items():
        canvas = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
        canvas.paste(sprite.image, (sprite.x - x0, sprite.y - y0))
        found[name] = Sprite(canvas, x0, y0)
    return found


def _mouth_seat(view: View) -> tuple[float, float] | None:
    """Nose-tip column, 37.5% of the way down to the chin tip."""
    marks = gates.face_landmarks(view)
    if marks is None:
        return None
    return (marks["seatX"], marks["seatY"])


def _wide_mouth(sprite: Sprite | None) -> bool:
    """A closed line or a smile. An open cavity makes the long axis unreliable."""
    if sprite is None or sprite.box is None:
        return False
    width = sprite.box[2] - sprite.box[0]
    height = sprite.box[3] - sprite.box[1]
    # A thin profile line turns into a jagged stair if it is resampled.
    if height <= 3:
        return False
    return width >= 2.0 * max(height, 1)


SCALE_RANGE = (0.7, 1.3)


def checked_scale(scale: float) -> float:
    scale = float(scale)
    if not SCALE_RANGE[0] <= scale <= SCALE_RANGE[1]:
        raise ValueError(f"mouth_scale {scale} is outside {SCALE_RANGE[0]}-{SCALE_RANGE[1]}")
    return scale


def tune_of(tune: dict | None, view: str) -> tuple[float, tuple[float, float]]:
    """``mouth_scale`` and ``mouth_offset`` for one pack view. Offset is a percent of face width."""
    row = (tune or {}).get(view) or (tune or {}).get(contract.web_view(view)) or {}
    # Three-quarter mouths read small at the front scale. 1.15 is the machine default.
    fallback = 1.15 if view in ("left", "right") else 1.0
    scale = checked_scale(row.get("scale", fallback))
    offset = row.get("offset", (0.0, 0.0))
    return scale, (float(offset[0]), float(offset[1]))


def align_mouth(view: View) -> View | None:
    """Turn every wide mouth so it stays perpendicular to the nose-chin line."""
    marks = gates.face_landmarks(view)
    if marks is None:
        return None

    def turned(sprite: Sprite) -> Sprite:
        if not _wide_mouth(sprite):
            return sprite
        angle = gates.mouth_angle(sprite)
        if angle is None:
            return sprite
        # mouth_angle is positive when the right side drops. PIL turns the other way.
        turn = angle - marks["tilt"]
        # The anchor gate allows 8 degrees. A smaller turn only resamples the stroke.
        if abs(turn) <= 8:
            return sprite
        # A small turn squares the mouth to the face. A larger one would redraw the pose.
        turn = float(np.clip(turn, -20.0, 20.0))
        ink_x = (sprite.box[0] + sprite.box[2]) / 2
        ink_y = (sprite.box[1] + sprite.box[3]) / 2
        local_x = ink_x - sprite.x
        local_y = ink_y - sprite.y
        pad = max(sprite.image.width, sprite.image.height) + 4
        canvas = Image.new("RGBA", (pad * 2, pad * 2), (0, 0, 0, 0))
        canvas.paste(sprite.image, (round(pad - local_x), round(pad - local_y)), sprite.image)
        image = _resample(canvas, turn=turn)
        return Sprite(image, round(ink_x - image.width / 2), round(ink_y - image.height / 2))

    visemes = {name: turned(sprite) for name, sprite in view.visemes.items()}
    # Ironic and thoughtful are drawn with a turn. Leave that expression.
    expressions = {
        name: sprite if name in {"ironic", "thoughtful"} else turned(sprite)
        for name, sprite in view.expressions.items()
    }
    moved = any(visemes[name] is not view.visemes[name] for name in visemes) or any(
        expressions[name] is not view.expressions[name] for name in expressions
    )
    if not moved:
        return None
    return changed(view, visemes=one_canvas(visemes), expressions=expressions)


def seat_mouth(view: View, offset: tuple[float, float] = (0.0, 0.0)) -> View | None:
    """Move every mouth onto the nose-tip seat of this view."""
    face = view.face
    if face is None or face.mouth is None:
        return None
    marks = gates.face_landmarks(view)
    if marks is None:
        return None
    want = (
        marks["seatX"] + offset[0] / 100.0 * marks["width"],
        marks["seatY"] + offset[1] / 100.0 * marks["width"],
    )
    dx, dy = round(want[0] - face.mouth[0]), round(want[1] - face.mouth[1])
    if not dx and not dy:
        return None

    def moved(group: dict[str, Sprite]) -> dict[str, Sprite]:
        return {name: Sprite(s.image, s.x + dx, s.y + dy) for name, s in group.items()}

    document = copy.deepcopy(view.document)
    for key in ("mouth", "mouthBox"):
        box = (document.get("mouthQA") or {}).get(key)
        if box:
            document["mouthQA"][key] = [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy]
    return changed(view, visemes=moved(view.visemes), expressions=moved(view.expressions), document=document)


def cap_mouth(view: View) -> View | None:
    """Shrink a mouth that opens or spreads past its limit, about its own top edge."""
    face = view.face
    if face is None:
        return None
    unit, touched = face.height, False

    def capped(sprite: Sprite, key: str) -> Sprite:
        nonlocal touched
        if not sprite.drawn:
            return sprite
        box = sprite.box
        ky = min(1.0, 0.97 * LIMITS.mouth_open[key] * unit / max(1, box[3] - box[1]))
        kx = min(1.0, 0.97 * LIMITS.mouth_width * unit / max(1, box[2] - box[0]))
        if ky == 1.0 and kx == 1.0:
            return sprite
        touched = True
        small = _scaled(sprite, max(kx, ky) if kx == 1.0 else kx, ky)
        return Sprite(small.image, small.x, small.y - round((small.y - box[1]) * (key != "X")))

    visemes = one_canvas({name: capped(s, name) for name, s in view.visemes.items()})
    rests = {name: capped(s, "rest") for name, s in view.expressions.items()}
    return changed(view, visemes=visemes, expressions=rests) if touched else None


# Resting mouths taken from the character's own visemes: (viseme, width, height, turn, flip).
_RESTS = {
    "neutral": ("X", 1.0, 1.0, 0.0, False), "happy": ("D", 0.95, 0.66, 0.0, False), "smug_smile": ("A", 1.10, 1.10, 0.0, False),
    "ironic": ("X", 0.90, 1.0, 7.0, False), "angry": ("B", 0.92, 0.90, 0.0, False), "stressed_grimace": ("B", 1.08, 0.72, -2.0, False),
    "sad": ("A", 0.80, 1.0, 0.0, True), "surprised": ("F", 1.0, 1.0, 0.0, False), "thoughtful": ("X", 0.68, 1.0, -5.0, False),
}


def _thin_mouth(view: View, sprite: Sprite | None) -> bool:
    """A line is not a mouth to copy. Newton profile X is 0.003 F."""
    if sprite is None or not sprite.drawn or sprite.box is None:
        return True
    height = sprite.box[3] - sprite.box[1]
    if height < LIMITS.mouth_min_px:
        return True
    face = view.face
    return bool(face and height < 0.03 * face.height)


def _solid(image: Image.Image) -> Image.Image:
    """The drawn set can peak below the ink threshold. Raise it so the stroke counts."""
    alpha = image.getchannel("A")
    peak = alpha.getextrema()[1]
    if peak < 12 or peak >= 250:
        return image
    solid = image.copy()
    solid.putalpha(alpha.point(lambda a, gain=255 / peak: min(255, int(a * gain))))
    return solid


def _ink_box(image: Image.Image) -> tuple[int, int, int, int] | None:
    return image.getchannel("A").point(lambda a: 255 if a >= 128 else 0).getbbox()


def _lift(image: Image.Image, min_h: int) -> Image.Image:
    """A closed drawn mouth still has to clear the height gate after a later scale."""
    image = _solid(image)
    box = _ink_box(image)
    if box is None or box[3] - box[1] >= min_h:
        return image
    # Nearest keeps the stroke solid. A soft resize can stay under the ink threshold.
    target = min_h
    for _ in range(8):
        part = image.crop(box)
        grown = part.resize((max(1, part.width), target), Image.Resampling.NEAREST)
        canvas = Image.new("RGBA", (max(image.width, grown.width + 2), max(image.height, target + 2)), (0, 0, 0, 0))
        canvas.paste(grown, ((canvas.width - grown.width) // 2, (canvas.height - target) // 2), grown)
        image = _solid(canvas)
        box = _ink_box(image)
        if box is not None and box[3] - box[1] >= min_h:
            return image
        target += 1
    return image


def rests(view: View) -> View | None:
    """Expression mouths the pack does not have, or that are only a line, from the visemes it does."""
    made = {}
    for name, (code, kx, ky, turn, flip) in _RESTS.items():
        source = view.visemes.get(code)
        have = view.expressions.get(name)
        missing = have is None or not have.drawn or _thin_mouth(view, have)
        if missing and not _thin_mouth(view, source):
            made[name] = _scaled(source, kx, ky, turn, flip)
    return changed(view, expressions=made) if made else None


def visemes(view: View) -> View | None:
    """Mouth shapes the pack does not have, from the shared drawn set."""
    face = view.face
    rest = view.mouth("X")
    thin = _thin_mouth(view, rest)
    gone = [code for code in contract.VISEMES if view.mouth(code) is None or _thin_mouth(view, view.visemes.get(code)) or thin]
    if not gone or face is None:
        return None
    from .. import mouthset  # noqa: PLC0415

    unit = face.height
    have = view.mouth("X")
    seat = _mouth_seat(view)
    centre = ((have.box[0] + have.box[2]) / 2, (have.box[1] + have.box[3]) / 2) if have else (
        seat if seat is not None else (face.eye_mid, face.eye_line + MOUTH_ALONG * unit))
    colours = {"outline": (*_ink(view), 255), "cavity": (30, 14, 16, 255), "teeth": (246, 242, 236, 255), "tongue": (178, 80, 84, 255)}
    caps = {code: 0.9 * LIMITS.mouth_open[code] * unit for code in contract.VISEMES}
    drawn = mouthset.draw_set(0.28 * unit, colours, squeeze=0.86 if view.look else 1.0, open_cap=caps)
    floor = max(LIMITS.mouth_min_px + 2, int(round(0.036 * unit)))
    made = {}
    for code in gone:
        image = _lift(drawn[code], floor if code in "XA" else LIMITS.mouth_min_px)
        made[code] = Sprite(image, round(centre[0] - image.width / 2), round(centre[1] - image.height / 2))
    return changed(view, visemes=one_canvas({**{k: v for k, v in view.visemes.items() if v.drawn}, **made}))


def split_moustache(view: View) -> View | None:
    """Lift a pale or dark moustache out of the head, so a mouth can open under it."""
    face = view.face
    if view.layer("mustache") or face is None or not view.eyes_track or view.name == "profile":
        return None
    unit, head = face.height, view.head_canvas
    seat = _mouth_seat(view)
    middle = face.mouth[0] if face.mouth else (seat[0] if seat is not None else face.eye_mid)
    y0, y1 = int(face.eye_line + 0.38 * unit), int(face.eye_line + 0.78 * unit)
    x0, x1 = max(0, int(middle - 0.62 * unit)), min(view.size[0], int(middle + 0.62 * unit))
    part = head[y0:y1, x0:x1]
    colours = paint.lab(part[..., :3])
    tone = gates.skin_tone(view)
    if tone is None:
        return None
    chroma = np.hypot(colours[..., 1], colours[..., 2])
    hair = (part[..., 3] >= 250) & (chroma < 0.55 * float(np.hypot(tone[1], tone[2]))) & (colours[..., 0] > 0.6 * tone[0])
    k = max(3, int(0.02 * unit)) | 1
    hair = cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    total, labels, stats, centres = cv2.connectedComponentsWithStats(hair, connectivity=8)
    best = max(range(1, total), key=lambda i: stats[i][4] - 3 * abs(centres[i][0] + x0 - middle), default=None)
    if best is None or stats[best][4] < 0.02 * unit * unit or not stats[best][0] + x0 < middle < stats[best][0] + stats[best][2] + x0:
        return None
    body = (labels == best).astype(np.uint8)
    # Its ink outline and shaded tips belong to it.
    reach = max(3, int(0.05 * unit)) | 1
    near = cv2.dilate(body, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach))).astype(bool)
    dark = near & (colours[..., 0] < 0.72 * tone[0]) & (part[..., 3] >= 250)
    dark &= np.arange(y0, y1)[:, None] > face.eye_line + 0.42 * unit
    mask = cv2.morphologyEx((body.astype(bool) | dark).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    total, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    mask = (labels == max(range(1, total), key=lambda i: stats[i][4])).astype(np.float32)
    alpha = np.minimum(1.0, cv2.GaussianBlur(mask, (0, 0), 0.6) * 1.2)
    layer = np.zeros_like(head)
    layer[y0:y1, x0:x1] = part
    layer[y0:y1, x0:x1, 3] = (alpha * 255).astype(np.uint8)
    hole = np.zeros(head.shape[:2], bool)
    grow = max(3, int(0.018 * unit)) | 1
    hole[y0:y1, x0:x1] = cv2.dilate(mask.astype(np.uint8), np.ones((grow, grow), np.uint8)).astype(bool)
    bare = paint.cel_fill(head, hole & (head[..., 3] >= 250))
    return changed(view, layers={"head": _head(view, bare), "mustache": paint.crop(layer)})


def clean_mouth(view: View) -> View | None:
    """Fill a painted mouth with nearby skin. A moustache that covers the mouth stays untouched."""
    if gates.mustache_covers_mouth(view):
        return None
    if gates.erased_mouth(view).passed:
        return None
    found = gates._mouth_zone(view)
    if found is None:
        return None
    zone, (x0, y0, x1, y1) = found
    hole = np.zeros(view.head_canvas.shape[:2], bool)
    hole[y0:y1, x0:x1] = zone
    moustache = view.layer("mustache")
    if moustache:
        # The dark fuzz under the hair line goes with it.
        hair = moustache.mask(view.size)
        reach = max(5, int(0.10 * view.face.height)) | 1
        under = cv2.dilate(hair.astype(np.uint8), np.ones((reach, 3), np.uint8)).astype(bool)
        hole |= under & (np.arange(hole.shape[0])[:, None] > view.face.eye_line + 0.45 * view.face.height)
    face = view.face
    hole &= view.head_canvas[..., 3] >= 250
    hole[int(face.chin - 0.08 * face.height):] = False
    # Keep the outline of the jaw out of the hole.
    solid = cv2.erode((view.head_canvas[..., 3] >= 250).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(2, int(0.02 * face.height)))
    hole &= solid.astype(bool)
    if view.name == "profile" and face.mouth is not None:
        # The profile line sits off the front mouth ellipse. Take the dark stroke in the lower face.
        unit = face.height
        y0 = max(0, int(face.mouth[1] - 0.08 * unit))
        y1 = min(view.size[1], int(face.chin - 0.10 * unit))
        x0 = max(0, int(face.mouth[0] - 0.28 * unit))
        x1 = min(view.size[0], int(face.mouth[0] + 0.28 * unit))
        band = np.zeros(hole.shape, bool)
        band[y0:y1, x0:x1] = True
        light = paint.lab(view.head_canvas[..., :3])[..., 0]
        skin = float(np.median(light[band & (view.head_canvas[..., 3] >= 250)])) if (band & (view.head_canvas[..., 3] >= 250)).any() else 70.0
        stroke = band & (view.head_canvas[..., 3] >= 250) & (light < 0.72 * skin)
        stroke = cv2.dilate(stroke.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        hole |= stroke & solid.astype(bool)
    if hole.sum() < 20:
        return None
    hole &= ~gates.mustache_mask(view)
    if hole.sum() < 20:
        return None
    return changed(view, layers={"head": _head(view, fill_skin(view.head_canvas, hole))})


def _plate_file(view: View, mirror: bool = False) -> Path | None:
    """The whole source plate for this view, when the pack still has it."""
    folder = Path(view.source)
    roots = [folder, folder.parent, folder.parent.parent]
    names = ("source_original.png", "_plate.png")
    for root in roots:
        for name in names:
            path = root / name
            if path.is_file():
                return path
    if mirror:
        return None
    return None


def _align_plate(head: np.ndarray, plate: np.ndarray, face) -> tuple[np.ndarray, float] | None:
    """Scale and place the plate so its nose sits on the head. Returns the canvas and the score."""
    tmpl_y0 = int(face.eye_line + 0.08 * face.height)
    tmpl_y1 = int(face.eye_line + 0.42 * face.height)
    tmpl_x0 = int(face.eye_mid - 0.18 * face.height)
    tmpl_x1 = int(face.eye_mid + 0.18 * face.height)
    tmpl_y0, tmpl_x0 = max(0, tmpl_y0), max(0, tmpl_x0)
    tmpl = head[tmpl_y0:tmpl_y1, tmpl_x0:tmpl_x1, :3]
    if tmpl.size == 0 or min(tmpl.shape[:2]) < 12:
        return None
    best = None
    for scale in np.linspace(0.74, 1.20, 24):
        width = int(round(plate.shape[1] * scale))
        height = int(round(plate.shape[0] * scale))
        if width < tmpl.shape[1] or height < tmpl.shape[0]:
            continue
        scaled = cv2.resize(plate, (width, height), interpolation=cv2.INTER_AREA)
        score = cv2.matchTemplate(scaled, tmpl, cv2.TM_CCOEFF_NORMED)
        _, value, _, loc = cv2.minMaxLoc(score)
        if best is None or value > best[0]:
            best = (float(value), float(scale), int(loc[0]), int(loc[1]))
    if best is None or best[0] < 0.90:
        return None
    _, scale, _, _ = best
    fine = None
    for scale in np.linspace(scale - 0.02, scale + 0.02, 17):
        width = int(round(plate.shape[1] * scale))
        height = int(round(plate.shape[0] * scale))
        scaled = cv2.resize(plate, (width, height), interpolation=cv2.INTER_AREA)
        if scaled.shape[0] < tmpl.shape[0] or scaled.shape[1] < tmpl.shape[1]:
            continue
        score = cv2.matchTemplate(scaled, tmpl, cv2.TM_CCOEFF_NORMED)
        _, value, _, loc = cv2.minMaxLoc(score)
        if fine is None or value > fine[0]:
            fine = (float(value), float(scale), int(loc[0]), int(loc[1]), width, height)
    if fine is None or fine[0] < 0.90:
        return None
    value, scale, lx, ly, width, height = fine
    ox, oy = tmpl_x0 - lx, tmpl_y0 - ly
    scaled = cv2.resize(plate, (width, height), interpolation=cv2.INTER_LANCZOS4)
    canvas = np.zeros((*head.shape[:2], 3), np.uint8)
    y0, x0 = max(0, oy), max(0, ox)
    y1, x1 = min(head.shape[0], oy + height), min(head.shape[1], ox + width)
    if y1 <= y0 or x1 <= x0:
        return None
    canvas[y0:y1, x0:x1] = scaled[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
    return canvas, value


def _plate_character(plate: np.ndarray) -> np.ndarray:
    """Pixels of the placed plate that belong to the drawing, including dark ink."""
    covered = plate.astype(np.int16).sum(2) > 0
    dark = plate.astype(np.int16).sum(2) <= 28
    walk = (dark | ~covered).astype(np.uint8)
    _count, labels = cv2.connectedComponents(walk, 4)
    border = set(labels[0, :]) | set(labels[-1, :]) | set(labels[:, 0]) | set(labels[:, -1])
    background = np.isin(labels, list(border))
    return covered & ~background


def restore_plate(view: View) -> View | None:
    """Replace a seamed or blurred face with the aligned source plate.

    The head cut and the brow patch are collage edges. The plate is one drawing,
    so the face comes back without those straight borders.
    """
    face = view.face
    if face is None:
        return None
    # A blurred mouth is regrained in place. Pasting the plate on a view that
    # already has no seam cuts a new jaw edge on the three-quarter.
    if gates.seam_detect(view).passed:
        return None
    path = _plate_file(view)
    if path is None:
        return None
    plate = np.asarray(Image.open(path).convert("RGB"))
    head = view.head_canvas
    candidates = [plate]
    if view.name == "right":
        candidates.append(plate[:, ::-1].copy())
    best = None
    for candidate in candidates:
        aligned = _align_plate(head, candidate, face)
        if aligned is None:
            continue
        if best is None or aligned[1] > best[1]:
            best = aligned
    if best is None:
        return None
    canvas_rgb, _score = best
    character = _plate_character(canvas_rgb)
    out = head.copy()
    # Hair stays the original pixels. The seam is on the face skin and the jaw.
    skin = cv2.dilate(gates.skin_mask(view).astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
    inside = (head[..., 3] >= 8) & character & skin
    out[..., :3][inside] = canvas_rgb[inside]
    # The old head stopped on a straight chin cut. The plate keeps the jaw curve.
    rgb = canvas_rgb.astype(np.int16)
    collar = (rgb.min(2) > 170) & ((rgb.max(2) - rgb.min(2)) < 40)
    y0 = max(0, int(face.chin - 0.08 * face.height))
    y1 = min(head.shape[0], int(face.chin + 0.28 * face.height))
    x0 = max(0, int(face.eye_mid - 0.42 * face.height))
    x1 = min(head.shape[1], int(face.eye_mid + 0.42 * face.height))
    jaw = np.zeros(head.shape[:2], bool)
    jaw[y0:y1, x0:x1] = character[y0:y1, x0:x1] & ~collar[y0:y1, x0:x1]
    # Keep the jaw under the face, not a new block of neck.
    jaw[: int(face.chin - 0.02 * face.height)] = False
    # Stop at the first collar row so the jaw keeps the plate curve.
    for y in range(y0, y1):
        if int(collar[y, x0:x1].sum()) > 0.45 * (x1 - x0):
            jaw[y:] = False
            break
    out[..., :3][jaw] = canvas_rgb[jaw]
    out[..., 3][jaw] = np.maximum(out[..., 3][jaw], 255)
    # Soften the jaw edge. Straight alpha, feathered, so the collar does not show a cut.
    alpha = out[..., 3].astype(np.float32)
    soft = cv2.GaussianBlur(alpha, (0, 0), 0.8)
    lower = np.zeros(alpha.shape, bool)
    lower[max(0, int(face.chin - 0.10 * face.height)):] = True
    edge = lower & (alpha >= 40) & ~cv2.erode((alpha >= 40).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    out[..., 3][edge] = np.clip(soft[edge], 0, 255).astype(np.uint8)
    out = grain_mouth(view, out)
    return changed(view, layers={"head": _head(view, out)})


def grain_mouth(view: View, image: np.ndarray) -> np.ndarray:
    """Put cheek grain back on the mouth skin. The mouth keeps its own shading."""
    face = view.face
    if face is None or face.mouth is None:
        return image
    if gates.blur_patch(changed(view, layers={"head": _head(view, image)})).passed:
        return image
    unit = face.height
    mx, my = face.mouth
    skin = (image[..., 3] >= 250) & gates.skin_mask(changed(view, layers={"head": _head(view, image)}))
    mouth = np.zeros(image.shape[:2], bool)
    mouth[max(0, int(my - 0.09 * unit)):int(my + 0.11 * unit), max(0, int(mx - 0.17 * unit)):int(mx + 0.17 * unit)] = True
    mouth &= skin
    light = cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2LAB)[..., 0]
    if mouth.any():
        mouth &= light >= float(np.median(light[mouth])) - 16
    cheek = np.zeros(image.shape[:2], bool)
    cheek[max(0, int(my - 0.08 * unit)):int(my + 0.12 * unit), max(0, int(mx - 0.40 * unit)):int(mx - 0.20 * unit)] = True
    cheek[max(0, int(my - 0.08 * unit)):int(my + 0.12 * unit), max(0, int(mx + 0.20 * unit)):int(mx + 0.40 * unit)] = True
    cheek &= skin
    if cheek.any():
        cheek &= light >= float(np.median(light[cheek])) - 16
    if int(mouth.sum()) < 20 or int(cheek.sum()) < 20:
        return image
    rgb = image[..., :3].astype(np.float32)
    detail = rgb - cv2.GaussianBlur(rgb, (0, 0), 1.2)
    # A cheek line is a large residual. The mouth gets the skin grain, not the line.
    limit = float(np.percentile(np.abs(detail[cheek]).mean(axis=1), 92))
    cheek &= np.abs(detail).mean(axis=2) <= max(limit, 1.0)
    if int(cheek.sum()) < 20:
        return image
    mouth_ys, mouth_xs = np.nonzero(mouth)
    cheek_ys, cheek_xs = np.nonzero(cheek)
    pick = (np.arange(len(mouth_ys)) * 17) % len(cheek_ys)
    grain = detail[cheek_ys[pick], cheek_xs[pick]]
    grain -= grain.mean(axis=0)
    feather = cv2.GaussianBlur(mouth.astype(np.float32), (0, 0), 3.2)[..., None]
    best = image
    for gain in (0.7, 0.9, 1.1, 1.3, 1.6, 1.9, 2.3, 2.8):
        mixed = rgb.copy()
        mixed[mouth_ys, mouth_xs] = rgb[mouth_ys, mouth_xs] + gain * grain
        painted = rgb * (1.0 - feather) + mixed * feather
        trial = image.copy()
        trial[..., :3] = np.clip(painted, 0, 255).astype(np.uint8)
        best = trial
        if gates.blur_patch(changed(view, layers={"head": _head(view, trial)})).passed:
            return trial
    return best


def fill_skin(image: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Fill a thin line from the skin just above and just below it, same column."""
    out = image.copy()
    known = (image[..., 3] >= 250) & ~hole
    height, width = hole.shape
    for x in range(width):
        ys = np.nonzero(hole[:, x])[0]
        if ys.size == 0:
            continue
        start = prev = int(ys[0])
        runs = []
        for y in ys[1:]:
            y = int(y)
            if y > prev + 1:
                runs.append((start, prev))
                start = y
            prev = y
        runs.append((start, prev))
        for top, bottom in runs:
            above, below = top - 1, bottom + 1
            if above < 0 or below >= height or not known[above, x] or not known[below, x]:
                continue
            span = below - above
            for y in range(top, bottom + 1):
                t = (y - above) / span
                out[y, x] = np.clip((1.0 - t) * image[above, x] + t * image[below, x], 0, 255)
    return out


def _clear_mouth_line(view: View) -> View | None:
    """Erase a painted mouth line left on the skin under a moustache. The moustache stays.

    The line is the local dip under the lip shade, not every dark pixel. The fill
    follows the skin above and below that dip, in the same column.
    """
    face = view.face
    edge = gates.mustache_edge(view)
    if face is None or face.mouth is None or edge is None:
        return None
    unit = face.height
    mx, my = face.mouth
    head = view.head_canvas
    # OpenCV L is 0-255. The lip shade under a moustache sits well below a lit cheek.
    light = cv2.cvtColor(head[..., :3], cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    skin = gates.skin_mask(view)
    cover = cv2.dilate(gates.mustache_mask(view).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    y0, y1 = max(4, int(edge) + 8), min(head.shape[0] - 5, int(my + 0.12 * unit))
    x0, x1 = max(0, int(mx - 0.16 * unit)), min(head.shape[1], int(mx + 0.16 * unit))
    stroke = np.zeros(head.shape[:2], bool)
    for y in range(y0, y1):
        vis = skin[y, x0:x1] & ~cover[y, x0:x1] & (head[y, x0:x1, 3] >= 250)
        if int(vis.sum()) < 8:
            continue
        row = light[y, x0:x1]
        above = light[y - 4, x0:x1]
        below = light[y + 4, x0:x1]
        dark = vis & (row < 150) & (row < above - 18) & (row < below - 8)
        if int(dark.sum()) >= 8:
            stroke[y, x0:x1] = dark
    stroke &= skin & ~cover & gates._mouth_mask(view)
    if int(stroke.sum()) < 12:
        return None
    return changed(view, layers={"head": _head(view, fill_skin(head, stroke))})


def hide_original_mouth(view: View) -> View | None:
    """Erase a mouth line left on the head when the seated sprite does not cover it."""
    face = view.face
    if face is None or face.mouth is None:
        return None
    if gates.mustache_covers_mouth(view):
        # Only erase a second line. A single seated mouth stays on the original head.
        if gates.double_mouth(view).passed:
            return None
        return _clear_mouth_line(view)
    unit = face.height
    mx, my = face.mouth
    y0, y1 = max(0, int(my - 0.14 * unit)), min(view.size[1], int(my + 0.14 * unit))
    x0, x1 = max(0, int(mx - 0.26 * unit)), min(view.size[0], int(mx + 0.26 * unit))
    head = view.head_canvas
    light = paint.lab(head[..., :3])[..., 0]
    skin = gates.skin_mask(view)
    tone = float(np.median(light[skin])) if skin.any() else 70.0
    stroke = np.zeros(head.shape[:2], bool)
    stroke[y0:y1, x0:x1] = skin[y0:y1, x0:x1] & (light[y0:y1, x0:x1] < 0.62 * tone)
    stroke &= ~gates.mustache_mask(view)
    covered = np.zeros(head.shape[:2], bool)
    for _mark, _key, sprite in gates._mouths(view):
        covered |= sprite.mask(view.size, 40)
    covered = cv2.dilate(covered.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    leftover = stroke & ~covered
    leftover = cv2.dilate(leftover.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    leftover &= skin & ~gates.mustache_mask(view)
    if int(leftover.sum()) < 8:
        return None
    return changed(view, layers={"head": _head(view, fill_skin(head, leftover))})


def _hard_edge(sprite: Sprite) -> bool:
    alpha = sprite.array[..., 3]
    opaque = alpha >= 240
    clear = alpha <= 20
    touch = np.zeros_like(clear)
    touch[1:] |= clear[:-1]
    touch[:-1] |= clear[1:]
    touch[:, 1:] |= clear[:, :-1]
    touch[:, :-1] |= clear[:, 1:]
    hard = int((opaque & touch).sum())
    soft = int(((alpha > 20) & (alpha < 240)).sum())
    return hard / max(1, hard + soft) > LIMITS.sprite_alias


def antialias_mouth(view: View) -> View | None:
    """Soften a hard mouth edge with premultiplied Lanczos. A mouth that already has alpha stays."""
    def soften(sprite: Sprite) -> Sprite:
        if not sprite.drawn or sprite.box is None or not _hard_edge(sprite):
            return sprite
        # A thin profile line turns into a stair if it is resampled.
        if sprite.box[3] - sprite.box[1] <= 3:
            return sprite
        wide, tall = sprite.image.size
        big = _resample(sprite.image, (max(1, wide * 2), max(1, tall * 2)))
        small = _resample(big, (wide, tall))
        return Sprite(small, sprite.x, sprite.y)

    visemes = {name: soften(sprite) for name, sprite in view.visemes.items()}
    expressions = {name: soften(sprite) for name, sprite in view.expressions.items()}
    moved = any(visemes[name] is not view.visemes[name] for name in visemes) or any(
        expressions[name] is not view.expressions[name] for name in expressions
    )
    return changed(view, visemes=visemes, expressions=expressions) if moved else None


# ------------------------------------------------------------------ eyes and brows

def blank_sockets(view: View) -> View | None:
    """Eye white and socket layers from the two empty white almonds of an eyeless head."""
    if view.layer("eye_socket") or not view.eyes_track:
        return None
    head = view.head_canvas
    solid = head[..., 3] >= 250
    ys, xs = np.nonzero(solid)
    if not ys.size:
        return None
    left, right, top, bottom = xs.min(), xs.max(), ys.min(), ys.max()
    area = (right - left) * (bottom - top)
    colours = paint.lab(head[..., :3])
    pale = solid & (colours[..., 0] > 80) & (np.hypot(colours[..., 1], colours[..., 2]) < 9)
    pale = cv2.morphologyEx(pale.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    total, labels, stats, centres = cv2.connectedComponentsWithStats(pale, connectivity=4)
    good = []
    for i in range(1, total):
        x, y, w, h, count = stats[i]
        inside = top + 0.35 * (bottom - top) < centres[i][1] < top + 0.75 * (bottom - top)
        if inside and 0.0008 * area < count < 0.03 * area and 1.1 < w / max(1, h) < 5 and count > 0.45 * w * h:
            good.append(i)
    pairs = [(a, b) for a in good for b in good if centres[a][0] < centres[b][0] and abs(centres[a][1] - centres[b][1]) < 0.06 * (bottom - top)
             and 0.4 < stats[a][4] / stats[b][4] < 2.5]
    if not pairs:
        return None
    pick = max(pairs, key=lambda pair: stats[pair[0]][4] + stats[pair[1]][4])
    opening = np.isin(labels, pick).astype(np.uint8)
    k = max(3, int(0.012 * (bottom - top))) | 1
    opening = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    soft = np.minimum(255, cv2.GaussianBlur(opening.astype(np.float32) * 255, (0, 0), 0.8)).astype(np.uint8)
    white = head.copy()
    white[..., 3] = soft
    socket = np.zeros_like(head)
    socket[..., :3], socket[..., 3] = 255, soft
    centre = sorted((float(centres[i][0]), float(centres[i][1])) for i in pick)
    document = copy.deepcopy(view.document)
    document.setdefault("mouthQA", {})["irises"] = [[round(x, 1), round(y, 1)] for x, y in centre]
    parts = {"eye_white": paint.crop(white), "eye_socket": paint.crop(socket)}
    return changed(view, layers={**parts, "eyes": parts["eye_white"]}, document=document)


def irises(view: View, colour: tuple[int, int, int] = (96, 66, 44)) -> View | None:
    socket = view.layer("eye_socket")
    if view.layer("iris") or not socket or not view.eyes_track or view.face is None:
        return None
    face = view.face
    canvas = np.zeros((view.size[1], view.size[0], 4), np.uint8)
    radius = 0.34 * min(box[3] - box[1] for box in face.eyes)
    radius = max(radius, 0.055 * face.height)
    centres = []
    for x0, y0, x1, y1 in face.eyes:
        centre = ((x0 + x1) / 2 + view.look * 0.06 * (x1 - x0), y0 + 0.50 * (y1 - y0))
        canvas = paint.over(canvas, paint.iris(view.size, centre, radius, colour))
        centres.append([round(centre[0], 1), round(centre[1], 1), round(radius, 1)])
    document = copy.deepcopy(view.document)
    narrow = min(box[2] - box[0] for box in face.eyes)
    document["eyeRig"] = {"maxShift": [round(max(1.0, 0.45 * (narrow / 2 - radius)), 1), round(0.25 * radius, 1)], "irises": centres}
    document.setdefault("mouthQA", {})["irises"] = [c[:2] for c in centres]
    return changed(view, layers={"iris": paint.crop(canvas)}, document=document)


def lids(view: View) -> View | None:
    """Half and closed lids, in the character's own skin and ink."""
    face = view.face
    gone = [name for name in contract.LID_LAYERS if view.layer(name) is None]
    if face is None or not face.eyes:
        return None
    if not gone:
        check = gates.eyes(view)
        if check.passed or ("closed lid" not in check.note and "half lid" not in check.note and "lid missing" not in check.note):
            return None
        gone = list(contract.LID_LAYERS)
    socket = view.layer("eye_socket")
    if socket:
        opening = socket.mask(view.size)
    else:
        opening = np.zeros((view.size[1], view.size[0]), np.uint8)
        for x0, y0, x1, y1 in face.eyes:
            cv2.ellipse(opening, (int((x0 + x1) / 2), int((y0 + y1) / 2)), (max(2, (x1 - x0) // 2), max(2, (y1 - y0) // 2)), 0, 0, 360, 1, -1)
        opening = opening.astype(bool)
    skin, ink = _tone(view), _ink(view)
    amount = {"eyes_half": 0.52, "eyes_closed": 1.0 if not view.eyes_track else 0.96}
    made = {}
    for name in gone:
        canvas = paint.lids(view.size, opening, face.eyes, skin, ink, face.height, amount[name])
        if name == "eyes_closed":
            canvas = _full_lid(canvas, opening, skin, face.height)
        made[name] = paint.crop(canvas)
    return changed(view, layers=made)


def _full_lid(canvas: np.ndarray, opening: np.ndarray, skin: tuple[int, int, int], unit: float) -> np.ndarray:
    """Skin under the lash too, so no white shows below a closed lid."""
    grow = 2 * max(2, int(round(0.012 * unit))) + 1
    whole = cv2.dilate(opening.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))
    under = np.zeros_like(canvas)
    under[..., :3] = skin
    under[..., 3] = np.minimum(255, cv2.GaussianBlur(whole.astype(np.float32) * 255, (0, 0), 0.7) * 1.1).astype(np.uint8)
    return paint.over(under, canvas)


def lift_brows(view: View) -> View | None:
    """Take a brow painted back onto the head and put it on the brow layer.

    The forehead under that stroke is filled from the skin just above it, so a
    raised brow does not leave the old stroke behind.
    """
    face = view.face
    if face is None or gates.brow_residue(view) <= LIMITS.brow_residue:
        return None
    head = view.head_canvas.copy()
    light = cv2.cvtColor(head[..., :3], cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    opening = view.layer("eye_socket") or view.layer("eyes")
    eye = np.zeros(head.shape[:2], bool) if opening is None else cv2.dilate(
        opening.mask(view.size).astype(np.uint8), np.ones((7, 7), np.uint8),
    ).astype(bool)
    hole = np.zeros(head.shape[:2], bool)
    layers: dict[str, Sprite] = {}
    for name in contract.BROW_LAYERS:
        layer = view.layer(name)
        if layer is None:
            continue
        near = cv2.dilate(layer.mask(view.size, 30).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        stroke = near & ~eye & (head[..., 3] >= 250) & (light < 118)
        stroke = cv2.dilate(stroke.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & near & ~eye
        if int(stroke.sum()) < 20:
            continue
        hole |= stroke
        ys, xs = np.nonzero(stroke)
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        sprite = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
        sprite[stroke[y0:y1, x0:x1]] = head[y0:y1, x0:x1][stroke[y0:y1, x0:x1]]
        layers[name] = Sprite(Image.fromarray(sprite, "RGBA"), x0, y0)
    if not hole.any() or not layers:
        return None
    filled = head.copy()
    donors = np.zeros((head.shape[1], 3), np.float32)
    have = np.zeros(head.shape[1], bool)
    for x in range(head.shape[1]):
        rows = np.nonzero(hole[:, x])[0]
        if rows.size == 0:
            continue
        top = int(rows.min())
        sample = []
        for y in range(top - 2, max(0, top - 14), -1):
            if head[y, x, 3] >= 250 and not hole[y, x] and light[y, x] > 150:
                sample.append(head[y, x, :3])
            if len(sample) >= 4:
                break
        if sample:
            donors[x] = np.median(np.asarray(sample), axis=0)
            have[x] = True
    idx = np.flatnonzero(have)
    if idx.size == 0:
        return None
    for channel in range(3):
        donors[idx, channel] = cv2.GaussianBlur(donors[idx, channel].reshape(1, -1), (0, 0), 2.0).ravel()
    for x in idx:
        rows = np.nonzero(hole[:, x])[0]
        filled[rows, x, :3] = np.clip(donors[x], 0, 255).astype(np.uint8)
    # Feather the rim so the filled brow does not leave a straight step.
    weight = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.6)[..., None]
    filled[..., :3] = np.clip(filled[..., :3] * weight + head[..., :3] * (1.0 - weight), 0, 255).astype(np.uint8)
    return changed(view, layers={"head": _head(view, filled), **layers})


def clear_brow_ghost(view: View) -> View | None:
    """Erase the pale rim a lifted brow leaves on the forehead.

    The dark stroke is already gone. What remains is a faint curve where that
    stroke used to sit, and it shows as soon as the brow is raised. Each bad
    pixel takes the forehead colour from the skin just above it, so the brow
    shade below stays.
    """
    face = view.face
    if face is None or view.name == "profile" or not face.eyes:
        return None
    head = view.head_canvas.copy()
    light = cv2.cvtColor(head[..., :3], cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    opening = view.layer("eye_socket") or view.layer("eyes")
    eye = np.zeros(head.shape[:2], bool) if opening is None else cv2.dilate(
        opening.mask(view.size).astype(np.uint8), np.ones((7, 7), np.uint8),
    ).astype(bool)
    hair = cv2.dilate(((head[..., 3] >= 250) & (light < 112)).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    turned = view.look != 0
    reach = 21 if turned else 15
    low = 0.015 if turned else 0.04
    delta = 3.5 if turned else 4.0
    zone = np.zeros(head.shape[:2], bool)
    for name in ("brow_left", "brow_right"):
        layer = view.layer(name)
        if layer is None:
            continue
        zone |= cv2.dilate(layer.mask(view.size, 20).astype(np.uint8), np.ones((reach, reach), np.uint8)).astype(bool)
    band = np.zeros_like(zone)
    band[
        max(0, int(face.eye_line - 0.36 * face.height)):min(head.shape[0], int(face.eye_line - low * face.height)),
        :,
    ] = True
    zone &= band & ~eye & ~hair & (head[..., 3] >= 250) & (light > 128)
    if int(zone.sum()) < 40:
        return None
    ref = np.full(head.shape[1], np.nan, np.float32)
    refc = np.zeros((head.shape[1], 3), np.float32)
    for x in range(head.shape[1]):
        rows = np.nonzero(zone[:, x])[0]
        if rows.size == 0:
            continue
        top = int(rows.min())
        sample: list[float] = []
        cols: list[np.ndarray] = []
        for y in range(top - 3, max(0, top - 16), -1):
            if head[y, x, 3] >= 250 and light[y, x] > 140 and not hair[y, x]:
                sample.append(float(light[y, x]))
                cols.append(head[y, x, :3].astype(np.float32))
            if len(sample) >= 6:
                break
        if len(sample) >= 3:
            ref[x] = float(np.median(sample))
            refc[x] = np.median(np.asarray(cols), axis=0)
    good = np.flatnonzero(~np.isnan(ref))
    if good.size < 8:
        return None
    for x in range(head.shape[1]):
        if np.isnan(ref[x]):
            nearest = good[np.argmin(np.abs(good - x))]
            ref[x] = ref[nearest]
            refc[x] = refc[nearest]
    ref = cv2.GaussianBlur(ref.reshape(1, -1), (0, 0), 2.0).ravel()
    for channel in range(3):
        refc[:, channel] = cv2.GaussianBlur(refc[:, channel].reshape(1, -1), (0, 0), 1.6).ravel()
    hole = zone & (np.abs(light - ref[None, :]) >= delta)
    hole = cv2.morphologyEx(hole.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool) & zone
    total, labels, stats, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8), 8)
    keep = np.zeros_like(hole)
    for index in range(1, total):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if 10 <= area <= 4000:
            keep |= labels == index
    hole = keep
    if int(hole.sum()) < 24:
        return None
    filled = head.copy()
    rows, cols_x = np.nonzero(hole)
    filled[rows, cols_x, :3] = np.clip(refc[cols_x], 0, 255).astype(np.uint8)
    weight = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.0)[..., None]
    mixed = np.clip(filled[..., :3] * weight + head[..., :3] * (1.0 - weight), 0, 255).astype(np.uint8)
    interior = cv2.erode(hole.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    filled[..., :3] = np.where(interior[..., None], filled[..., :3], mixed)
    feather = cv2.dilate(hole.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    out = head.copy()
    out[feather] = filled[feather]
    if np.array_equal(out, head):
        return None
    return changed(view, layers={"head": _head(view, out)})


def heal_scars(view: View) -> View | None:
    """Replace torn brow pixels with the skin beside them. The brow layer itself is not touched."""
    face = view.face
    if face is None:
        return None
    specks = gates.scar_mask(view)
    if specks.sum() < 4:
        return None
    hole = cv2.dilate(specks.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    eye = view.layer("eye_socket") or view.layer("eyes")
    if eye:
        hole &= ~cv2.dilate(eye.mask(view.size).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    if hole.sum() < 4:
        return None
    head = view.head_canvas.copy()
    light = cv2.cvtColor(head[..., :3], cv2.COLOR_RGB2LAB)[..., 0]
    filled = head.copy()
    height, width = hole.shape
    # Same-row skin keeps the brow shade. A square blur flattens that shade into a seam.
    for y, x in zip(*np.nonzero(hole)):
        sample = []
        for dx in range(1, 7):
            for xx in (x - dx, x + dx):
                if 0 <= xx < width and not hole[y, xx] and head[y, xx, 3] >= 250 and light[y, xx] > 100:
                    sample.append(head[y, xx, :3])
            if len(sample) >= 4:
                break
        if len(sample) >= 2:
            filled[y, x, :3] = np.median(np.asarray(sample), axis=0)
    return changed(view, layers={"head": _head(view, filled)})


def _brow_cut(view: View, side: str) -> bool:
    check = gates.brows(view)
    return f"{side} brow is cut straight" in check.note


def solid_ink(view: View) -> View | None:
    """A mouth drawn too faint to count as ink is the same drawing at full opacity."""
    def boost(sprite: Sprite) -> Sprite:
        peak = sprite.image.getchannel("A").getextrema()[1]
        if peak < 12 or peak >= 250:
            return sprite
        image = sprite.image.copy()
        image.putalpha(image.getchannel("A").point(lambda a, gain=255 / peak: min(255, int(a * gain))))
        return Sprite(image, sprite.x, sprite.y)

    visemes = {name: boost(sprite) for name, sprite in view.visemes.items()}
    expressions = {name: boost(sprite) for name, sprite in view.expressions.items()}
    if all(visemes[name] is view.visemes[name] for name in visemes) and all(expressions[name] is view.expressions[name] for name in expressions):
        return None
    return changed(view, visemes=visemes, expressions=expressions)


def open_speech(view: View) -> View | None:
    """Open D until speech is visibly wider than the rest mouth."""
    face, rest, wide = view.face, view.mouth("X"), view.mouth("D")
    if face is None or rest is None or wide is None or rest.box is None or wide.box is None:
        return None
    gain = ((wide.box[3] - wide.box[1]) - (rest.box[3] - rest.box[1])) / face.height
    if gain >= LIMITS.mouth_range:
        return None
    need = (rest.box[3] - rest.box[1]) + LIMITS.mouth_range * face.height * 1.15
    ky = need / max(1, wide.box[3] - wide.box[1])
    opened = _scaled(wide, 1.0, ky)
    # Keep the top of the mouth on the lip line.
    opened = Sprite(opened.image, opened.x, wide.box[1])
    return changed(view, visemes={"D": opened})


def inside_face(view: View) -> View | None:
    """Slide a mouth that left the skin back onto it, without changing its drawing."""
    face = view.face
    if face is None:
        return None
    skin = gates.skin_mask(view)
    dist = cv2.distanceTransform(skin.astype(np.uint8), cv2.DIST_L2, 5)
    margin = 0.0 if view.name == "profile" else max(2.0, LIMITS.mouth_edge * face.height)
    seat = _mouth_seat(view)
    target = seat[0] if seat is not None else (face.mouth[0] if face.mouth else face.eye_mid)

    def placed(sprite: Sprite) -> bool:
        drawn = sprite.mask(view.size)
        if not drawn.any() or float((drawn & ~skin).sum()):
            return False
        if view.name == "profile":
            return not gates._ahead_of_lip(view, drawn)
        return float(dist[drawn].min()) >= margin

    def slide(sprite: Sprite) -> Sprite:
        if not sprite.drawn or sprite.box is None:
            return sprite
        if placed(sprite):
            return sprite
        best, best_score = sprite, 1e9
        for step in range(-80, 81):
            trial = Sprite(sprite.image, sprite.x + step, sprite.y)
            if not trial.drawn or trial.box is None:
                continue
            drawn = trial.mask(view.size)
            out = float((drawn & ~skin).sum()) / max(1, int(drawn.sum()))
            centre = (trial.box[0] + trial.box[2]) / 2
            score = out * 1000 + abs(centre - target)
            if placed(trial):
                score = abs(centre - target)
            if score < best_score:
                best, best_score = trial, score
        return best

    visemes = {name: slide(sprite) for name, sprite in view.visemes.items()}
    expressions = {name: slide(sprite) for name, sprite in view.expressions.items()}
    moved = any(visemes[name].x != view.visemes[name].x for name in visemes) or any(
        expressions[name].x != view.expressions[name].x for name in expressions
    )
    return changed(view, visemes=visemes, expressions=expressions) if moved else None


def scale_mouth(view: View, scale: float) -> View | None:
    """Uniform scale of every mouth about its own centre. Scale 1 leaves the pixels untouched."""
    scale = checked_scale(scale)
    if abs(scale - 1.0) < 1e-6:
        return None

    def scaled(sprite: Sprite) -> Sprite:
        if not sprite.drawn or sprite.box is None:
            return sprite
        return _scaled(sprite, scale, scale)

    visemes = {name: scaled(sprite) for name, sprite in view.visemes.items()}
    expressions = {name: scaled(sprite) for name, sprite in view.expressions.items()}
    return changed(view, visemes=visemes, expressions=expressions)


def place_mouth(view: View, scale: float = 1.0, offset: tuple[float, float] = (0.0, 0.0)) -> View:
    """Seat the mouths already drawn on this view. No redraw, and no resample at scale 1."""
    scaled = scale_mouth(view, scale)
    if scaled is not None:
        view = scaled
    for step in (
        align_mouth,
        lambda item: seat_mouth(item, offset),
        fit_mouth,
        lambda item: seat_mouth(item, offset),
        fit_mouth,
        same_mouth_canvas,
        antialias_mouth,
    ):
        trial = step(view)
        if trial is not None:
            view = trial
    return view


def fit_mouth(view: View) -> View | None:
    """Uniform scale, only when a seated mouth leaves the skin. The drawing stays the original."""
    face = view.face
    if face is None:
        return None
    skin = gates.skin_mask(view)
    dist = cv2.distanceTransform(skin.astype(np.uint8), cv2.DIST_L2, 5)
    margin = max(2.0, LIMITS.mouth_edge * face.height)

    def inside(sprite: Sprite) -> bool:
        drawn = sprite.mask(view.size)
        if not drawn.any() or float((drawn & ~skin).sum()):
            return False
        if view.name == "profile":
            return not gates._ahead_of_lip(view, drawn)
        return float(dist[drawn].min()) >= margin

    def fitted(sprite: Sprite) -> Sprite:
        if not sprite.drawn or sprite.box is None or inside(sprite):
            return sprite
        # A one-pixel line stays as drawn. Scaling it turns the stroke into stairs.
        if sprite.box[3] - sprite.box[1] <= 3:
            return sprite
        centre = ((sprite.box[0] + sprite.box[2]) / 2, (sprite.box[1] + sprite.box[3]) / 2)
        # A shrink past three quarters stops reading as the drawn mouth.
        for step in range(19, 14, -1):
            scale = step / 20
            small = _scaled(sprite, scale, scale)
            placed = Sprite(small.image, round(centre[0] - small.image.width / 2), round(centre[1] - small.image.height / 2))
            # _scaled keeps the ink centre; put that centre back on the seat of this sprite.
            if placed.box is not None:
                placed = Sprite(
                    placed.image,
                    placed.x + round(centre[0] - (placed.box[0] + placed.box[2]) / 2),
                    placed.y + round(centre[1] - (placed.box[1] + placed.box[3]) / 2),
                )
            if inside(placed):
                return placed
        return sprite

    visemes = {name: fitted(sprite) for name, sprite in view.visemes.items()}
    expressions = {name: fitted(sprite) for name, sprite in view.expressions.items()}
    moved = any(visemes[name] is not view.visemes[name] for name in visemes) or any(
        expressions[name] is not view.expressions[name] for name in expressions
    )
    return changed(view, visemes=visemes, expressions=expressions) if moved else None


def _largest_blob(mask: np.ndarray) -> np.ndarray:
    total, labels, stats, _centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if total <= 1:
        return mask.astype(bool)
    best = max(range(1, total), key=lambda i: stats[i][4])
    return labels == best


def drop_stray_iris(view: View) -> View | None:
    """Keep the eye that sits on the face. A profile pack sometimes stores a second eye on the nose."""
    if view.face is None:
        return None
    socket = view.layer("eye_socket")
    if socket is None:
        return None
    visible = _largest_blob(socket.mask(view.size))
    layers = {}
    for name in ("eye_socket", "eye_white", "iris", "eyes"):
        layer = view.layer(name)
        if layer is None:
            continue
        canvas = layer.on(view.size).copy()
        keep = cv2.dilate(visible.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
        stray = (canvas[..., 3] >= 40) & ~keep
        if stray.any():
            canvas[stray] = 0
            layers[name] = paint.crop(canvas)
    return changed(view, layers=layers) if layers else None


def same_mouth_canvas(view: View) -> View | None:
    """One canvas for the visemes, so speech does not jump."""
    drawn = {name: sprite for name, sprite in view.visemes.items() if sprite.drawn}
    if len(drawn) < 2:
        return None
    centres = {(round(s.x + s.image.width / 2), round(s.y + s.image.height / 2)) for s in drawn.values()}
    if len(centres) == 1 and len({s.image.size for s in drawn.values()}) == 1:
        return None
    return changed(view, visemes={**view.visemes, **one_canvas(drawn)})


def brows(view: View) -> View | None:
    """A missing or sliced brow from its good twin, else two drawn ones."""
    face = view.face
    if face is None or not face.eyes:
        return None
    if view.name == "profile":
        side = "right" if view.layer("brow_right") or not view.layer("brow_left") else "left"
        if view.layer(f"brow_{side}") is not None and not _brow_cut(view, side):
            return None
        return changed(view, layers={f"brow_{side}": paint.crop(paint.brow(view.size, face.eyes[0], side, face.height, _ink(view)))})
    if len(face.eyes) < 2:
        return None
    broken = {side: view.layer(f"brow_{side}") is None or _brow_cut(view, side) for side in ("left", "right")}
    if not any(broken.values()):
        return None
    if all(broken.values()):
        ink = _ink(view)
        return changed(view, layers={f"brow_{side}": paint.crop(paint.brow(view.size, box, side, face.height, ink))
                                     for side, box in (("left", face.eyes[0]), ("right", face.eyes[-1]))})
    bad = "left" if broken["left"] else "right"
    good = "right" if bad == "left" else "left"
    twin = view.layer(f"brow_{good}")
    box, eye, target = twin.box, face.eyes[-1 if good == "right" else 0], face.eyes[0 if bad == "left" else -1]
    part = ImageOps.mirror(twin.image.crop((box[0] - twin.x, box[1] - twin.y, box[2] - twin.x, box[3] - twin.y)))
    ratio = (target[2] - target[0]) / max(1, eye[2] - eye[0])
    part = part.resize((max(4, round(part.width * ratio)), part.height), Image.Resampling.LANCZOS)
    # Same distance to its own eye, mirrored.
    centre = (target[0] + target[2]) / 2 - ((box[0] + box[2]) / 2 - (eye[0] + eye[2]) / 2) * ratio
    lift = target[1] - eye[1]
    return changed(view, layers={f"brow_{bad}": Sprite(part, round(centre - part.width / 2), box[1] + lift)})


# ------------------------------------------------------------------ whole view

def _moved(view: View, scale: float, dx: float, dy: float) -> View:
    """One similarity for every part: the drawing is not stretched."""

    def sprite(old: Sprite, thin: bool = False) -> Sprite:
        size = (max(1, round(old.image.width * scale)), max(1, round(old.image.height * scale)))
        image = old.image.resize(size, Image.Resampling.LANCZOS) if scale != 1 else old.image
        if thin and scale < 1:
            # A one-pixel closed mouth fades out when it shrinks.
            image.putalpha(image.getchannel("A").point(lambda a: min(255, int(a / max(scale, 0.4)))))
        return Sprite(image, round(old.x * scale + dx), round(old.y * scale + dy))

    def point(x: float, y: float) -> list[float]:
        return [round(x * scale + dx, 1), round(y * scale + dy, 1)]

    document = copy.deepcopy(view.document)
    quality = document.get("mouthQA") or {}
    for key in ("mouth", "mouthBox", "face"):
        if quality.get(key):
            quality[key] = [*point(*quality[key][:2]), *point(*quality[key][2:])]
    if quality.get("eyes"):
        quality["eyes"] = [[*point(*box[:2]), *point(*box[2:])] for box in quality["eyes"]]
    if quality.get("irises"):
        quality["irises"] = [point(*p[:2]) for p in quality["irises"]]
    rig = document.get("eyeRig") or {}
    if rig.get("maxShift"):
        rig["maxShift"] = [round(v * scale, 2) for v in rig["maxShift"]]
    if rig.get("irises"):
        rig["irises"] = [[*point(*p[:2]), round((p[2] if len(p) > 2 else 4) * scale, 1)] for p in rig["irises"]]
    human = document.get("humanEyes") or {}
    for key in ("sclera", "forehead"):
        if human.get(key):
            human[key] = [*point(*human[key][:2]), *point(*human[key][2:])]
    if human.get("iris"):
        human["iris"] = [*point(*human["iris"][:2]), round(human["iris"][2] * scale, 1)]
    for key in ("lines", "painted"):
        if human.get(key):
            human[key] = {state: round(y * scale + dy) for state, y in human[key].items()}
    for key in ("browBottom", "eyeTop"):
        if human.get(key) is not None:
            human[key] = round(human[key] * scale + dy)
    if human.get("browHeight"):
        human["browHeight"] = round(human["browHeight"] * scale)
    if human.get("shift"):
        human["shift"] = [round(v * scale, 2) for v in human["shift"]]
    if document.get("headPivot"):
        document["headPivot"] = [round(v) for v in point(*document["headPivot"][:2])]
    if document.get("browModel"):
        from .. import brow_draw  # noqa: PLC0415

        document["browModel"] = brow_draw.transform_model(document["browModel"], scale, (dx, dy))
    for cheek in (document.get("fx") or {}).values():
        if isinstance(cheek, dict) and "x" in cheek:
            cheek["x"], cheek["y"] = (round(v) for v in point(cheek["x"], cheek["y"]))
            cheek["w"], cheek["h"] = round(cheek["w"] * scale), round(cheek["h"] * scale)
    document.pop("anchors", None)
    return replace(view, layers={k: sprite(s) for k, s in view.layers.items()}, visemes={k: sprite(s, True) for k, s in view.visemes.items()},
                   expressions={k: sprite(s, True) for k, s in view.expressions.items()}, document=document)


def match_scale(view: View, front: View) -> View | None:
    """Give the view the face height and eye line of the front."""
    if view.face is None or front.face is None:
        return None
    scale = front.face.height / view.face.height
    middle = view.size[0] / 2
    return _moved(view, scale, middle - middle * scale, front.face.eye_line - view.face.eye_line * scale)


def match_tone(view: View, tone: np.ndarray) -> View | None:
    """Move the skin of the view to ``tone``. Hair, cloth and ink keep their colour."""
    own = gates.skin_tone(view)
    if own is None:
        return None
    step = (tone - own).astype(np.float32)
    layers = {}
    for name in ("head", *contract.LID_LAYERS):
        layer = view.layer(name)
        if not layer:
            continue
        array = np.asarray(layer.image).copy()
        colours = paint.lab(array[..., :3])
        away = np.hypot(colours[..., 1] - own[1], colours[..., 2] - own[2])
        weight = np.clip((14 - away) / 6, 0, 1) * np.clip((colours[..., 0] - 0.25 * own[0]) / (0.3 * own[0]), 0, 1)
        array[..., :3] = paint.rgb(colours + step * weight[..., None])
        layers[name] = Sprite(Image.fromarray(array, "RGBA"), layer.x, layer.y)
    return changed(view, layers=layers)


def mirror(view: View, name: str) -> View:
    """The other three-quarter. The approved packs were accepted with a mirrored right view."""
    width = view.size[0]

    def flip(sprite: Sprite) -> Sprite:
        return Sprite(ImageOps.mirror(sprite.image), width - sprite.x - sprite.image.width, sprite.y)

    swap = {"brow_left": "brow_right", "brow_right": "brow_left"}
    document = copy.deepcopy(view.document)
    quality = document.get("mouthQA") or {}
    for key in ("mouth", "mouthBox", "face"):
        if quality.get(key):
            x0, y0, x1, y1 = quality[key]
            quality[key] = [width - x1, y0, width - x0, y1]
    if quality.get("eyes"):
        quality["eyes"] = [[width - b[2], b[1], width - b[0], b[3]] for b in quality["eyes"]]
    if quality.get("irises"):
        quality["irises"] = [[width - p[0], p[1]] for p in quality["irises"]]
    rig = document.get("eyeRig") or {}
    if rig.get("irises"):
        rig["irises"] = [[width - p[0], *p[1:]] for p in rig["irises"]]
    human = document.get("humanEyes") or {}
    for key in ("sclera", "forehead"):
        if human.get(key):
            x0, y0, x1, y1 = human[key]
            human[key] = [width - x1, y0, width - x0, y1]
    if human.get("iris"):
        human["iris"][0] = width - human["iris"][0]
    if document.get("headPivot"):
        document["headPivot"][0] = width - document["headPivot"][0]
    if document.get("browModel"):
        from .. import brow_draw  # noqa: PLC0415

        document["browModel"] = brow_draw.mirror_model(document["browModel"], width)
    for cheek in (document.get("fx") or {}).values():
        if isinstance(cheek, dict) and "x" in cheek:
            cheek["x"] = width - cheek["x"] - cheek["w"]
            cheek["mirrored"] = not cheek.get("mirrored", False)
    document.pop("anchors", None)
    return View(name, view.size, {swap.get(k, k): flip(s) for k, s in view.layers.items()}, {k: flip(s) for k, s in view.visemes.items()},
                {k: flip(s) for k, s in view.expressions.items()}, view.source, view.eyes_track, document)


# Gate -> repairs tried in order. The parts a view lacks come first because later gates measure them.
Repair = Callable[[View], "View | None"]
REPAIRS: dict[str, tuple[tuple[str, Repair], ...]] = {
    "completeness": (("solid_ink", solid_ink), ("blank_sockets", blank_sockets), ("irises", irises), ("lids", lids)),
    "anchors": (("same_mouth_canvas", same_mouth_canvas), ("seat_mouth", seat_mouth)),
    "mouth_anchor": (("align_mouth", align_mouth), ("seat_mouth", seat_mouth), ("same_mouth_canvas", same_mouth_canvas)),
    "mouth_inside": (("inside_face", inside_face), ("seat_mouth", seat_mouth), ("fit_mouth", fit_mouth)),
    "eyes": (("drop_stray_iris", drop_stray_iris), ("blank_sockets", blank_sockets), ("irises", irises), ("lids", lids)),
}


def _faults(view: View) -> dict[str, int]:
    """Failed gates with how many things are wrong in each, so half a fix still counts."""
    if view.face is None:
        return {"completeness": len(gates.missing(view)), "anchors": 1}
    found = {}
    for gate in gates.PER_VIEW:
        check = gate(view)
        if not check.passed:
            found[check.gate] = 1 + check.note.count(";") + check.note.count(",") + len(check.marks)
    if view.face is not None:
        scars = int(gates.brow_scar(view))
        if scars > LIMITS.brow_scar:
            found["scars"] = scars
    return found


def repair_view(view: View, rounds: int = 3) -> tuple[View, list[str]]:
    """Keep a repair only when the view then has fewer faults."""
    done: list[str] = []
    faults = _faults(view)
    for _round in range(rounds):
        before = view
        for gate in contract.GATES:
            for name, step in REPAIRS.get(gate, ()):
                if gate not in faults:
                    break
                trial = step(view)
                if trial is None:
                    continue
                after = _faults(trial)
                gained = after.get("completeness", 0) < faults.get("completeness", 0)
                quieter = after.get("scars", 0) < faults.get("scars", 0)
                # A face that can be measured shows faults the blank view hid. Keep the part anyway.
                faced = view.face is None and trial.face is not None
                if gained or quieter or faced or sum(after.values()) < sum(faults.values()):
                    view, faults = trial, after
                    done.append(name)
        if view is before or not faults:
            break
    return view, done


def _shift_columns(sprite: Sprite, line: np.ndarray, fill: np.ndarray, x0: int) -> Sprite:
    """Move each ink column onto ``line``. The stroke is resampled, so the edge stays smooth."""
    image = np.asarray(sprite.image.convert("RGBA"))
    height, width = image.shape[:2]
    map_x = np.tile(np.arange(width, dtype=np.float32), (height, 1))
    map_y = np.tile(np.arange(height, dtype=np.float32)[:, None], (1, width))
    for index, x in enumerate(range(x0, min(width, x0 + len(line)))):
        # A positive shift moves the stroke down. The sample comes from above that row.
        map_y[:, x] = np.arange(height, dtype=np.float32) - float(line[index] - fill[index])
    warped = cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return Sprite(Image.fromarray(warped, "RGBA"), sprite.x, sprite.y)


def _column_centres(sprite: Sprite) -> tuple[np.ndarray, int] | None:
    image = np.asarray(sprite.image.convert("RGBA"))
    ink = image[..., 3] >= 16
    ys, xs = np.nonzero(ink)
    if xs.size == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    centres = []
    for x in range(x0, x1 + 1):
        column = np.nonzero(ink[:, x])[0]
        centres.append(float(column.mean()) if column.size else np.nan)
    centres = np.asarray(centres, np.float32)
    known = np.isfinite(centres)
    if int(known.sum()) < 4:
        return None
    fill = np.interp(np.arange(len(centres)), np.flatnonzero(known), centres[known])
    return fill, x0


def _straight_line(sprite: Sprite) -> Sprite:
    """Level the stroke onto one row. The original ink stays; the line does not become a bar."""
    found = _column_centres(sprite)
    if found is None:
        return sprite
    fill, x0 = found
    line = np.full(len(fill), float(np.median(fill)), np.float32)
    return _shift_columns(sprite, line, fill, x0)


def _tilt_line(sprite: Sprite, amount: float = 0.055) -> Sprite:
    """Tip the stroke so one end sits above the other. A smile is not a tilt."""
    found = _column_centres(sprite)
    if found is None:
        return sprite
    fill, x0 = found
    mid = float(np.median(fill))
    # Image y grows downward. The screen-right end sits lower, a slight crooked line.
    line = mid + np.linspace(-0.5, 0.5, len(fill)) * amount * max(1, len(fill) - 1)
    return _shift_columns(sprite, line, fill, x0)


def _shift_curve(sprite: Sprite, target: float) -> Sprite:
    """Move each column so the mouth curve lands on ``target``. The stroke stays."""
    shape = gates.mouth_shape(sprite)
    if shape is None or sprite.box is None:
        return sprite
    image = np.asarray(sprite.image.convert("RGBA"))
    ink = image[..., 3] >= 16
    ys, xs = np.nonzero(ink)
    if xs.size == 0:
        return sprite
    x0, x1 = int(xs.min()), int(xs.max())
    width = max(1, x1 - x0)
    centres = []
    for x in range(x0, x1 + 1):
        column = np.nonzero(ink[:, x])[0]
        centres.append(float(column.mean()) if column.size else np.nan)
    centres = np.asarray(centres, np.float32)
    known = np.isfinite(centres)
    if int(known.sum()) < 4:
        return sprite
    fill = np.interp(np.arange(len(centres)), np.flatnonzero(known), centres[known])
    mid = float(fill[len(fill) // 2])
    # Curve is (corner - centre) / width. Ends sit target widths away from the middle.
    ends = mid + target * width
    line = mid + (ends - mid) * np.abs(np.linspace(-1.0, 1.0, len(fill)))
    return _shift_columns(sprite, line, fill, x0)


def _emotion_assignment(names: list[str], measured: dict, view: str) -> dict[str, str]:
    """Match each expression to a mouth that fits the table. A mouth that already fits stays."""
    assigned: dict[str, str] = {}
    used: set[str] = set()
    for name in names:
        if not gates.shape_fault(name, measured[name], view):
            assigned[name] = name
            used.add(name)
    open_names = [name for name in names if name not in assigned]
    open_sources = [source for source in names if source not in used]
    owner: dict[str, str] = {}

    def place(name: str, seen: set[str]) -> bool:
        for source in open_sources:
            if source in seen or gates.shape_fault(name, measured[source], view):
                continue
            seen.add(source)
            held = owner.get(source)
            if held is None or place(held, seen):
                owner[source] = name
                return True
        return False

    for name in open_names:
        place(name, set())
    for source, name in owner.items():
        assigned[name] = source
        used.add(source)
    leftover_names = [name for name in names if name not in assigned]
    leftover_sources = [source for source in names if source not in used]
    for name, source in zip(leftover_names, leftover_sources):
        assigned[name] = source
    return assigned


def match_emotions(view: View) -> View | None:
    """Give each expression the mouth whose shape matches the contract table."""
    names = [name for name in contract.EXPRESSION_ORDER if name in view.expressions and view.expressions[name].drawn]
    if not names:
        return None
    measured = {name: gates.mouth_shape(view.expressions[name]) for name in names}
    assigned = _emotion_assignment(names, measured, view.name)
    expressions = dict(view.expressions)
    notes = []
    for name, source in assigned.items():
        if source != name:
            expressions[name] = view.expressions[source]
            notes.append(f"{name} took the {source} mouth")
    # A frown with no donor is the smile turned over. A straight rest is the same line, flattened.
    for name in names:
        sprite = expressions[name]
        fault = gates.shape_fault(name, gates.mouth_shape(sprite), view.name)
        if not fault:
            continue
        spec = contract.MOUTH_SHAPES[name]
        if spec.curve == "down":
            flipped = _scaled(sprite, 1.0, 1.0, 0.0, True)
            if not gates.shape_fault(name, gates.mouth_shape(flipped), view.name):
                expressions[name] = flipped
                notes.append(f"{name} turned over so the corners drop")
                continue
            bent = _shift_curve(sprite, 0.06)
            if not gates.shape_fault(name, gates.mouth_shape(bent), view.name):
                expressions[name] = bent
                notes.append(f"{name} bent so the corners drop")
                continue
        if spec.curve == "up":
            bent = _shift_curve(sprite, -0.06)
            if not gates.shape_fault(name, gates.mouth_shape(bent), view.name):
                expressions[name] = bent
                notes.append(f"{name} bent so the corners rise")
                continue
        if spec.curve == "flat":
            flat = _straight_line(sprite)
            if not gates.shape_fault(name, gates.mouth_shape(flat), view.name):
                expressions[name] = flat
                notes.append(f"{name} straightened")
                continue
        if spec.curve == "crooked":
            tilted = _tilt_line(sprite)
            if not gates.shape_fault(name, gates.mouth_shape(tilted), view.name):
                expressions[name] = tilted
                notes.append(f"{name} eased to a slight tilt")
    if not notes:
        return None
    document = copy.deepcopy(view.document)
    document["emotionFixes"] = notes
    return changed(view, expressions=expressions, document=document)


def correct_emotions(view: View) -> View | None:
    """Bend a mouth that no longer matches its label. Do not swap labels again."""
    expressions = dict(view.expressions)
    notes = []
    for name in contract.EXPRESSION_ORDER:
        sprite = expressions.get(name)
        if sprite is None or not sprite.drawn:
            continue
        if not gates.shape_fault(name, gates.mouth_shape(sprite), view.name):
            continue
        spec = contract.MOUTH_SHAPES[name]
        fixed = None
        note = ""
        if spec.curve == "down":
            flipped = _scaled(sprite, 1.0, 1.0, 0.0, True)
            if not gates.shape_fault(name, gates.mouth_shape(flipped), view.name):
                fixed, note = flipped, f"{name} turned over so the corners drop"
            else:
                bent = _shift_curve(sprite, 0.06)
                if not gates.shape_fault(name, gates.mouth_shape(bent), view.name):
                    fixed, note = bent, f"{name} bent so the corners drop"
        elif spec.curve == "up":
            bent = _shift_curve(sprite, -0.06)
            if not gates.shape_fault(name, gates.mouth_shape(bent), view.name):
                fixed, note = bent, f"{name} bent so the corners rise"
        elif spec.curve == "flat":
            flat = _straight_line(sprite)
            if not gates.shape_fault(name, gates.mouth_shape(flat), view.name):
                fixed, note = flat, f"{name} straightened"
        elif spec.curve == "crooked":
            tilted = _tilt_line(sprite)
            if not gates.shape_fault(name, gates.mouth_shape(tilted), view.name):
                fixed, note = tilted, f"{name} eased to a slight tilt"
        if fixed is not None:
            expressions[name] = fixed
            notes.append(note)
    if not notes:
        return None
    document = copy.deepcopy(view.document)
    document["emotionFixes"] = list(document.get("emotionFixes") or []) + notes
    return changed(view, expressions=expressions, document=document)


def repair(pack: Pack, tune: dict | None = None) -> tuple[Pack, dict[str, list[str]]]:
    """Every free fix, then the fixes that compare views. The source pack is not touched."""
    done: dict[str, list[str]] = {}
    views: dict[str, View] = {}
    for name, view in pack.views.items():
        restored = restore_plate(view)
        if restored is not None:
            view = restored
            done.setdefault(name, []).append("restore_plate")
        lifted = lift_brows(view)
        if lifted is not None:
            view = lifted
            done.setdefault(name, []).append("lift_brows")
        shaped = brows(view)
        if shaped is not None:
            view = shaped
            done.setdefault(name, []).append("brows")
        for _pass in range(4):
            if gates.brow_scar(view) <= LIMITS.brow_scar:
                break
            healed = heal_scars(view)
            if healed is None or gates.brow_scar(healed) >= gates.brow_scar(view):
                break
            view = healed
            if "heal_scars" not in done.get(name, []):
                done.setdefault(name, []).append("heal_scars")
        # A lifted brow can leave a pale curve the residue gate does not see.
        if not gates.brows(pack.views[name]).passed:
            cleared = clear_brow_ghost(view)
            if (
                cleared is not None
                and gates.brows(cleared).passed
                and gates.seam_detect(cleared).passed
                and gates.brow_scar(cleared) <= gates.brow_scar(view) + 4
            ):
                view = cleared
                done.setdefault(name, []).append("clear_brow_ghost")
                for _pass in range(3):
                    if gates.brow_scar(view) <= LIMITS.brow_scar:
                        break
                    healed = heal_scars(view)
                    if healed is None or gates.brow_scar(healed) >= gates.brow_scar(view):
                        break
                    view = healed
                    if "heal_scars" not in done.get(name, []):
                        done.setdefault(name, []).append("heal_scars")
        # Match the filed drawings before a turn or a seat changes the curve.
        matched = match_emotions(view)
        if matched is not None:
            view = matched
            done.setdefault(name, []).extend(matched.document.get("emotionFixes") or ["match_emotions"])
        views[name], steps = repair_view(view)
        if steps:
            done.setdefault(name, []).extend(steps)
        corrected = correct_emotions(views[name])
        if corrected is not None:
            views[name] = corrected
            done.setdefault(name, []).extend(
                [note for note in (corrected.document.get("emotionFixes") or []) if note not in done.get(name, [])]
                or ["correct_emotions"]
            )
    for name, twin in (("right", "left"), ("left", "right")):
        if name not in views and twin in views:
            views[name] = mirror(views[twin], name)
            done.setdefault(name, []).append(f"mirror_{twin}")
    # Heads stay the original pixels. Mouths that are already drawn are only placed.
    # A painted mouth is erased only when the source head still carries one.
    painted = {name for name, view in pack.views.items() if not gates.erased_mouth(view).passed}
    for name, view in list(views.items()):
        if name in painted:
            cleaned = clean_mouth(view)
            if cleaned is not None:
                views[name] = view = cleaned
                done.setdefault(name, []).append("clean_mouth")
        scale, offset = tune_of(tune, name)
        placed = place_mouth(view, scale, offset)
        if placed is not view:
            views[name] = view = placed
            done.setdefault(name, []).append("place_mouth")
        document = copy.deepcopy(view.document)
        if document.get("mouthScale") != scale:
            document["mouthScale"] = scale
            views[name] = view = changed(view, document=document)
        hidden = hide_original_mouth(view)
        if hidden is not None:
            views[name] = view = hidden
            done.setdefault(name, []).append("hide_original_mouth")
        seated = seat_mouth(view, offset)
        if seated is not None:
            views[name] = view = seated
            done.setdefault(name, []).append("seat_mouth")
        slid = inside_face(view)
        if slid is not None:
            views[name] = view = slid
            done.setdefault(name, []).append("inside_face")
        if view.face is not None and not gates.blur_patch(view).passed:
            grained = grain_mouth(view, view.head_canvas.copy())
            if not np.array_equal(grained, view.head_canvas):
                views[name] = view = changed(view, layers={"head": _head(view, grained)})
                done.setdefault(name, []).append("grain_mouth")
        corrected = correct_emotions(view)
        if corrected is not None:
            views[name] = corrected
            done.setdefault(name, []).extend(
                [note for note in (corrected.document.get("emotionFixes") or []) if note not in done.get(name, [])]
                or ["correct_emotions"]
            )
    return Pack(pack.folder, pack.name, pack.eyes_track, views, pack.layout), done


# ------------------------------------------------------------------ storage

_ORDER = (("torso", 0), ("neck", 1), ("head", 2), ("eyes", 3), ("eye_white", 3), ("iris", 4), ("eye_socket", 4), ("eyes_half", 5),
          ("eyes_closed", 6), ("brows", 7), ("brow_left", 8), ("brow_right", 8), ("mustache", 11))


def save_view(view: View, folder: Path) -> dict[str, Any]:
    """Write one view in the layout the renderer reads (``view.json`` with relative files)."""
    folder.mkdir(parents=True, exist_ok=True)
    layers = dict(view.layers)
    if "torso" not in layers and "body" in layers:
        layers["torso"] = layers.pop("body")
    layers.setdefault("neck", Sprite(Image.new("RGBA", (2, 2)), 0, 0))
    pair = [layers[f"brow_{side}"].on(view.size).copy() for side in ("left", "right") if f"brow_{side}" in layers]
    if pair:
        layers["brows"] = paint.crop(pair[0] if len(pair) == 1 else paint.over(*pair))

    def write(name: str, sprite: Sprite, relative: str, z: int) -> dict[str, Any]:
        path = folder / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        sprite.image.save(path, format="PNG", optimize=True)
        row = {"name": name, "url": relative, "x": sprite.x, "y": sprite.y, "w": sprite.image.width, "h": sprite.image.height, "z": z}
        return row if name in ("torso", "neck", "head", "mustache") else {**row, "parent": "head"}

    document = copy.deepcopy(view.document)
    document["canvas"] = {"w": view.size[0], "h": view.size[1]}
    document["layers"] = [write(name, layers[name], f"{name}.png", z) for name, z in _ORDER if name in layers]
    document["visemes"] = {code: write(f"mouth_{code}", view.visemes[code], f"mouths/{code}.png", 10) for code in contract.VISEMES if code in view.visemes}
    document["expressions"] = {name: write(f"expression_{name}", sprite, f"expressions/{name}.png", 10) for name, sprite in view.expressions.items() if sprite.drawn}
    kept = {}
    for name, row in (document.get("fx") or {}).items():
        source = Path(view.source) / str(row.get("url") or "") if isinstance(row, dict) else None
        if source and source.is_file():
            with Image.open(source) as image:
                art = image.convert("RGBA")
            art = ImageOps.mirror(art) if row.get("mirrored") else art
            target = folder / "fx" / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            art.resize((row["w"], row["h"]), Image.Resampling.LANCZOS).save(target, format="PNG", optimize=True)
            kept[name] = {**{k: v for k, v in row.items() if k != "mirrored"}, "url": f"fx/{source.name}"}
    if kept:
        document["fx"] = kept
    else:
        document.pop("fx", None)
    quality = document.setdefault("mouthQA", {})
    quality.setdefault("mouths", "human" if view.eyes_track else "aiwake drawn set")
    quality.setdefault("mouthless", True)
    face = view.face
    if face:
        quality["eyes"] = [list(box) for box in face.eyes]
        quality["irises"] = [[round(x), round(y)] for x, y in face.irises]
        if face.mouth:
            rest = view.mouth("X").box
            quality["mouth"] = quality["mouthBox"] = list(rest)
    (folder / "view.json").write_text(json.dumps(document, indent=2), encoding="utf-8")
    return document
