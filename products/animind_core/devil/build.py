"""Build the devil matrix pack from the three mouthless plates.

The cut is ``create_puppet.remove_background``, the Aiwake factory entry that
``one_shot_factory`` uses. Mouths come from the Aiwake drawn library, tinted to the
red skin, and sit on the nose-chin seat of each view. Eyes and brows are cut from the plate.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from products.aiwake.animator.factory.create_puppet import remove_background
from products.animind_core import mouthset
from products.animind_core.devil import gates as devil_gates
from products.animind_core.matrix import contract, gates, paint, repair
from products.animind_core.matrix.pack import INK, Pack, Sprite, View, load

CANVAS = (1080, 1920)
MASTER_MIN_H = 1024
VIEWS = (("front", "devil_front.jpg"), ("left", "devil_34left.jpg"), ("right", "devil_34right.jpg"))
AMBER = (214, 148, 42)
EXPRESSION_MOUTHS = contract.EXPRESSION_ORDER


def _rgba(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGBA")).copy()


def cut_plate(path: Path) -> Image.Image:
    """Aiwake factory cut via ``create_puppet.remove_background``. Horns and hair kept."""
    cache = Path("/tmp/devil_cuts") / (path.stem + ".png")
    if not cache.is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        from products.animind_core.spend.guard import admit_unpriced

        with admit_unpriced(provider="local", model="remove_background", operation="cutout"):
            remove_background(path, cache)
    cut = Image.open(cache).convert("RGBA")
    if cut.height < MASTER_MIN_H:
        scale = MASTER_MIN_H / cut.height
        cut = cut.resize((max(1, round(cut.width * scale)), MASTER_MIN_H), Image.Resampling.LANCZOS)
    return cut.convert("RGBA")


def frame_master(cut: Image.Image) -> Image.Image:
    """Standard 9:16 bust: the plate fills a canvas at least 1K tall."""
    canvas = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
    fitted = cut.resize(CANVAS, Image.Resampling.LANCZOS) if cut.size != CANVAS else cut
    canvas.alpha_composite(fitted)
    return canvas


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def skin_mask(rgba: np.ndarray) -> np.ndarray:
    lab = _lab(rgba[..., :3])
    return (rgba[..., 3] >= 250) & (lab[..., 1] > 18) & (lab[..., 0] > 28) & (lab[..., 0] < 78)


def amber_mask(rgba: np.ndarray) -> np.ndarray:
    rgb = rgba[..., :3].astype(np.int16)
    return (
        (rgba[..., 3] >= 200)
        & (rgb[..., 0] > 140)
        & (rgb[..., 1] > 70)
        & (rgb[..., 1] < 200)
        & (rgb[..., 2] < 100)
        & (rgb[..., 0] > rgb[..., 1] + 18)
        & (rgb[..., 1] > rgb[..., 2] + 16)
    )


def find_irises(rgba: np.ndarray) -> list[tuple[float, float, float]]:
    """Amber iris plus the dark pupil, left to right: ``(cx, cy, radius)``."""
    mask = amber_mask(rgba).astype(np.uint8)
    count, labels, stats, centres = cv2.connectedComponentsWithStats(mask, 8)
    rgb = rgba[..., :3].astype(np.int16)
    found = []
    ranked = []
    for index in range(1, count):
        if stats[index][4] < 12:
            continue
        ranked.append(index)
    ranked.sort(key=lambda index: float(centres[index][0]))
    for index in ranked[:2]:
        cx, cy = float(centres[index][0]), float(centres[index][1])
        radius = 0.5 * max(stats[index][2], stats[index][3])
        disc = _disc((rgba.shape[1], rgba.shape[0]), (cx, cy), radius * 1.55)
        pupil = disc & (rgba[..., 3] >= 200) & (rgb.max(axis=2) < 55)
        full = (labels == index) | pupil
        ys, xs = np.nonzero(full)
        if xs.size:
            cx, cy = float(xs.mean()), float(ys.mean())
            radius = 0.5 * max(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
        found.append((cx, cy, float(max(4.0, radius))))
    return found


def sclera_mask(rgba: np.ndarray) -> np.ndarray:
    """Painted eye white. The devil sclera is warm and light, not the red skin."""
    rgb = rgba[..., :3].astype(np.int16)
    return (
        (rgba[..., 3] >= 200)
        & (rgb[..., 0] > 140)
        & (rgb[..., 1] > 120)
        & (rgb[..., 2] > 100)
        & (rgb[..., 0] < rgb[..., 1] + 45)
    )


def _eye_opening(rgba: np.ndarray, iris: tuple[float, float, float]) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Almond opening: painted white, amber iris and the pupil, closed across the dark rim."""
    cx, cy, radius = iris
    height, width = rgba.shape[:2]
    rgb = rgba[..., :3].astype(np.int16)
    disc = _disc((width, height), (cx, cy), radius + 1.5)
    pupil = disc & (rgba[..., 3] >= 200) & (rgb.max(axis=2) < 62)
    seed = sclera_mask(rgba) | amber_mask(rgba) | pupil
    x0, x1 = max(0, int(cx - 2.9 * radius)), min(width, int(cx + 2.9 * radius) + 1)
    y0, y1 = max(0, int(cy - 1.25 * radius)), min(height, int(cy + 1.35 * radius) + 1)
    local = np.zeros((height, width), np.uint8)
    local[y0:y1, x0:x1] = seed[y0:y1, x0:x1].astype(np.uint8)
    local = cv2.morphologyEx(local, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    flood = local.copy()
    cv2.floodFill(flood, np.zeros((height + 2, width + 2), np.uint8), (0, 0), 1)
    local = ((local > 0) | (flood == 0)).astype(np.uint8)
    count, labels, stats, centres = cv2.connectedComponentsWithStats(local, 8)
    label = int(labels[int(round(cy)), int(round(cx))]) if 0 <= cy < height and 0 <= cx < width else 0
    opening = np.zeros((height, width), bool)
    if label == 0:
        half_w, half_h = int(radius * 2.4), int(radius * 1.15)
        box = (int(cx - half_w), int(cy - half_h), int(cx + half_w), int(cy + half_h))
        opening |= _opening_mask((width, height), box)
        return opening, box
    opening = labels == label
    # The sclera tips sit just outside the closed rim. Take them, then smooth the almond.
    tips = sclera_mask(rgba) & cv2.dilate(opening.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    opening |= tips
    opening = cv2.morphologyEx(opening.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)
    ys, xs = np.nonzero(opening)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return opening, box


def _eye_box(rgba: np.ndarray, iris: tuple[float, float, float]) -> tuple[int, int, int, int]:
    return _eye_opening(rgba, iris)[1]


def _disc(size: tuple[int, int], centre: tuple[float, float], radius: float) -> np.ndarray:
    mask = np.zeros((size[1], size[0]), np.uint8)
    cv2.circle(mask, (int(round(centre[0])), int(round(centre[1]))), max(2, int(round(radius))), 255, -1)
    return mask.astype(bool)


def _opening_mask(size: tuple[int, int], box: tuple[int, int, int, int]) -> np.ndarray:
    mask = np.zeros((size[1], size[0]), np.uint8)
    x0, y0, x1, y1 = box
    cv2.ellipse(
        mask,
        (int((x0 + x1) / 2), int((y0 + y1) / 2)),
        (max(3, (x1 - x0) // 2), max(2, (y1 - y0) // 2)),
        0, 0, 360, 255, -1,
    )
    return mask.astype(bool)


def cut_eyes(head: np.ndarray, irises: list[tuple[float, float, float]]) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Lift the painted iris and keep the painted sclera. The hole under the iris is that same white."""
    size = (head.shape[1], head.shape[0])
    plate = head.copy()
    white = np.zeros_like(head)
    iris_layer = np.zeros_like(head)
    socket = np.zeros_like(head)
    boxes = []
    centres = []
    radius_min = min(item[2] for item in irises)
    for iris in irises:
        opening, box = _eye_opening(plate, iris)
        boxes.append(box)
        disc = _disc(size, (iris[0], iris[1]), iris[2] + 1.2)
        sclera = opening & sclera_mask(plate)
        if int(sclera.sum()) < 8:
            sclera = opening & ~disc & (plate[..., 3] >= 200)
        fill = np.median(plate[..., :3][sclera], axis=0) if sclera.any() else np.array([196, 176, 164])
        skin_ring = cv2.dilate(opening.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~opening & skin_mask(plate)
        skin = np.median(plate[..., :3][skin_ring], axis=0) if skin_ring.any() else np.array([150, 42, 38])
        # The moving iris needs white under it. Copy the painted white everywhere else.
        white[opening] = plate[opening]
        white[opening, 3] = 255
        # Lift the whole disc. The lid hides the part outside the opening, and that part must not stay on the head.
        # The disc covers the iris and the pupil. The lash and the brow stay on the head.
        under = disc
        white[opening & under, :3] = fill.astype(np.uint8)
        white[opening & under, 3] = 255
        pale = opening & ~sclera & ~under
        if pale.any():
            white[pale, :3] = fill.astype(np.uint8)
        head[under & opening, :3] = fill.astype(np.uint8)
        head[under & opening, 3] = 255
        lid_cover = under & ~opening & (plate[..., 3] >= 200)
        head[lid_cover, :3] = skin.astype(np.uint8)
        head[lid_cover, 3] = 255
        socket[opening, :3] = 255
        socket[opening, 3] = 255
        centres.append([round(iris[0], 1), round(iris[1], 1), round(iris[2], 1)])
    layers = {"eye_white": white, "iris": iris_layer, "eye_socket": socket}
    meta = {"boxes": boxes, "centres": centres, "radius": radius_min}
    return head, layers, meta


def paint_iris_from_plate(plate: np.ndarray, irises: list[tuple[float, float, float]]) -> np.ndarray:
    """Amber iris, pupil and highlight, cut from the plate and clipped to the opening."""
    canvas = np.zeros_like(plate)
    size = (plate.shape[1], plate.shape[0])
    for iris in irises:
        opening, _box = _eye_opening(plate, iris)
        disc = _disc(size, (iris[0], iris[1]), iris[2] + 1.2)
        rgb = plate[..., :3].astype(np.int16)
        pupil = opening & (rgb.max(axis=2) < 62) & cv2.dilate(disc.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        keep = (disc | pupil) & opening
        canvas[keep] = plate[keep]
        canvas[keep, 3] = 255
    return canvas


def brow_masks(head: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> list[np.ndarray]:
    """Brow strokes above each eye, taken from the plate. The lid crease stays on the head."""
    lab = _lab(head[..., :3])
    masks = []
    for box in boxes:
        x0, y0, x1, y1 = box
        eye_h = max(8, y1 - y0)
        pad = max(36, int(0.95 * (x1 - x0)))
        xa, xb = max(0, x0 - pad), min(head.shape[1], x1 + pad)
        # Search down toward the lid, then keep only the brow run in each column.
        ya = max(0, y0 - max(52, int(2.3 * eye_h)))
        yb = max(ya + 8, y0 - 2)
        band = np.zeros(head.shape[:2], bool)
        region = head[ya:yb, xa:xb]
        if region.size == 0:
            masks.append(band)
            continue
        local = lab[ya:yb, xa:xb]
        skin = (region[..., 3] >= 200) & (local[..., 1] > 16) & (local[..., 0] > 22)
        brow = (region[..., 3] >= 200) & (local[..., 0] < 16) & (region[..., :3].max(axis=2) < 72)
        if skin.any():
            brow &= local[..., 0] < float(np.median(local[..., 0][skin])) - 12
        band[ya:yb, xa:xb] = brow
        band = _brow_stroke(band, ya, yb)
        band = cv2.morphologyEx(band.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8)).astype(bool)
        count, labels, stats, centres = cv2.connectedComponentsWithStats(band.astype(np.uint8), 8)
        keep = np.zeros(head.shape[:2], bool)
        best = None
        eye_w = max(8, x1 - x0)
        for index in range(1, count):
            width = int(stats[index][2])
            height = int(stats[index][3])
            if stats[index][4] < 24 or width < 0.45 * eye_w or width < 1.4 * height:
                continue
            if best is None or stats[index][4] > stats[best][4]:
                best = index
        if best is not None:
            keep = labels == best
            keep = _grow_brow_tips(keep, head, ya, yb)
        masks.append(keep)
    return masks


def _grow_brow_tips(mask: np.ndarray, head: np.ndarray, ya: int, yb: int) -> np.ndarray:
    """Take the dark tapered ends. Growth stays on the stroke and does not drop into the lid."""
    if not mask.any():
        return mask
    dark = (head[..., 3] >= 200) & (head[..., :3].max(axis=2) < 64)
    dark[:ya] = False
    dark[yb:] = False
    floor = np.full(mask.shape[1], -1, np.int32)
    for x in range(mask.shape[1]):
        ys = np.nonzero(mask[:, x])[0]
        if ys.size:
            floor[x] = int(ys.max())
    # Carry the stroke floor sideways so a tip can follow the taper, not the lid.
    known = floor >= 0
    if known.any():
        idx = np.arange(mask.shape[1])
        floor = np.interp(idx, idx[known], floor[known]).astype(np.int32)
    grown = mask.copy()
    for _ in range(12):
        near = cv2.dilate(grown.astype(np.uint8), np.ones((1, 3), np.uint8)).astype(bool)
        near |= cv2.dilate(grown.astype(np.uint8), np.ones((3, 1), np.uint8)).astype(bool)
        add = near & dark & ~grown
        ys, xs = np.nonzero(add)
        if ys.size == 0:
            break
        keep = ys <= floor[xs] + 1
        if not keep.any():
            break
        grown[ys[keep], xs[keep]] = True
    return grown


def _brow_stroke(band: np.ndarray, ya: int, yb: int) -> np.ndarray:
    """Keep the upper dark run in each column. The shadow under the brow stays off the sprite."""
    keep = np.zeros(band.shape, bool)
    for x in range(band.shape[1]):
        col = band[ya:yb, x]
        if not col.any():
            continue
        runs: list[tuple[int, int]] = []
        start = None
        for i, on in enumerate(col):
            if on and start is None:
                start = i
            elif not on and start is not None:
                runs.append((start, i))
                start = None
        if start is not None:
            runs.append((start, len(col)))
        # The brow is the highest run that is thick enough to be the stroke.
        chosen = None
        for a, b in runs:
            if b - a >= 3:
                chosen = (a, b)
                break
        if chosen is None:
            chosen = max(runs, key=lambda run: run[1] - run[0])
        a, b = chosen
        # Stop where the stroke lifts. A later dark run is the lid crease.
        limit = min(b, a + 32)
        keep[ya + a: ya + limit, x] = True
    return keep


def lift_brows(head: np.ndarray, masks: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    layers = []
    hole = np.zeros(head.shape[:2], bool)
    for mask in masks:
        layer = np.zeros_like(head)
        # Keep the painted stroke and its soft edge. The lid crease stays on the head.
        fringe = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        stroke = fringe & (head[..., 3] >= 200) & (head[..., :3].max(axis=2) < 96)
        # The lid crease sits just under the stroke. Leave it on the head.
        floor = np.full(mask.shape[1], mask.shape[0], np.int32)
        for x in range(mask.shape[1]):
            ys = np.nonzero(mask[:, x])[0]
            if ys.size:
                floor[x] = int(ys.max()) + 2
        rows = np.arange(mask.shape[0])[:, None]
        stroke &= rows <= floor[None, :]
        # A plate highlight sitting on the brow is not part of the stroke.
        pale = stroke & (head[..., :3].max(axis=2) > 88)
        stroke &= ~pale
        layer[stroke] = head[stroke]
        layers.append(layer)
        hole |= stroke | pale
    if hole.any():
        # The brow sits on a lid shadow. A local forehead sample keeps the fill from turning into a dark patch.
        hole = cv2.dilate(hole.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        head = _fill_from_forehead(head, hole, masks)
        head = _despeckle_brows(head, masks)
    return head, layers


def _erase_lid_glare(head: np.ndarray, masks: list[np.ndarray], boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    """A plate highlight under the brow stays hidden until the brow moves. Paint it with lid skin."""
    out = head.copy()
    band = np.zeros(head.shape[:2], bool)
    for mask in masks:
        if mask.any():
            band |= cv2.dilate(mask.astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool)
    if boxes:
        # The lid highlight sits on the top edge of the eye box. Sclera is excluded by colour below.
        band[max(0, min(box[1] for box in boxes) + 20) :] = False
    rgb = out[..., :3].astype(np.int16)
    skin = (
        band
        & (out[..., 3] >= 250)
        & (rgb[..., 0] > 70)
        & (rgb[..., 0] > rgb[..., 1] + 28)
        & (rgb[..., 0] > rgb[..., 2] + 28)
        & (rgb[..., 1] < 40)
        & (rgb.max(axis=2) < 150)
    )
    if int(skin.sum()) < 12:
        return out
    light = cv2.cvtColor(out[..., :3], cv2.COLOR_RGB2LAB)[..., 0]
    local = cv2.medianBlur(light, 15).astype(np.int16)
    light = light.astype(np.int16)
    glare = (
        band
        & (out[..., 3] >= 250)
        & (rgb.max(axis=2) < 180)
        & (rgb[..., 0] > rgb[..., 1] + 16)
        & (rgb[..., 0] > rgb[..., 2] + 16)
        & (rgb[..., 1] < 150)
        & (light > local + 4)
    )
    if not glare.any():
        return out
    tone = np.median(out[..., :3][skin], axis=0).astype(np.uint8)
    # Grow the spot so the pale rim goes with it, then blur the lid back together.
    glare = cv2.dilate(glare.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & band & (out[..., 3] >= 250)
    glare &= (out[..., :3].max(axis=2) < 185) & (out[..., 0].astype(np.int16) > out[..., 1].astype(np.int16) + 16)
    out[glare, :3] = tone
    soft = cv2.GaussianBlur(out[..., :3], (0, 0), 1.6)
    edge = cv2.dilate(glare.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & band & (out[..., 3] >= 250)
    edge &= out[..., :3].max(axis=2) < 185
    out[edge, :3] = soft[edge]
    return out


def _fill_from_forehead(head: np.ndarray, hole: np.ndarray, masks: list[np.ndarray]) -> np.ndarray:
    """Inpaint the lifted brow from the forehead, then settle the fill to the local skin."""
    del masks
    out = head.copy()
    if not hole.any():
        return out
    # Copy the nearest lid-shadow skin. A forehead tone reads as a light rectangle once the brow lifts.
    rgb = head[..., :3].astype(np.int16)
    skin = (
        (head[..., 3] >= 250)
        & ~hole
        & (rgb[..., 0] > 70)
        & (rgb[..., 0] > rgb[..., 1] + 12)
        & (rgb[..., 0] > rgb[..., 2] + 12)
        & (rgb.max(axis=2) < 200)
        & (rgb.min(axis=2) > 18)
    )
    fallback = np.median(head[..., :3][skin], axis=0) if skin.any() else np.array([140, 38, 34], np.float32)
    source = head[..., :3].copy()
    zone = cv2.dilate(hole.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
    foreign = zone & (head[..., 3] >= 200) & ~skin
    if skin.any() and foreign.any():
        _dist, labels = cv2.distanceTransformWithLabels(
            (~skin).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL,
        )
        zeros = np.column_stack(np.nonzero(skin))
        for y, x in np.column_stack(np.nonzero(foreign)):
            index = int(labels[y, x]) - 1
            if 0 <= index < len(zeros):
                sy, sx = zeros[index]
                source[y, x] = head[sy, sx, :3]
            else:
                source[y, x] = fallback.astype(np.uint8)
    filled = cv2.inpaint(cv2.cvtColor(source, cv2.COLOR_RGB2BGR), hole.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA)
    rgb_fill = cv2.cvtColor(filled, cv2.COLOR_BGR2RGB)
    soft = cv2.GaussianBlur(cv2.medianBlur(rgb_fill, 7), (0, 0), 1.4)
    out[hole, :3] = soft[hole]
    out[hole, 3] = 255
    ring = cv2.dilate(hole.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool) & skin
    if int(ring.sum()) >= 20:
        target = np.median(head[..., :3][ring].astype(np.float32), axis=0)
        current = np.median(out[..., :3][hole].astype(np.float32), axis=0)
        shifted = out[..., :3].astype(np.float32)
        shifted[hole] = np.clip(shifted[hole] + (target - current), 0, 255)
        held = head[..., :3].copy()
        held[hole] = cv2.GaussianBlur(shifted.astype(np.uint8), (0, 0), 1.1)[hole]
        out[..., :3] = held
    rim = cv2.dilate(hole.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~hole & (head[..., 3] >= 250)
    if rim.any():
        mixed = out[..., :3].astype(np.int16)
        mixed[rim] = (head[rim, :3].astype(np.int16) + out[rim, :3].astype(np.int16)) // 2
        out[..., :3] = mixed.astype(np.uint8)
    # Soften the cut so a lifted brow does not show a hard rectangle.
    soft = cv2.GaussianBlur(out[..., :3], (0, 0), 2.2)
    band = cv2.dilate(hole.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & (head[..., 3] >= 250)
    out[band, :3] = soft[band]
    return out


def _despeckle_brows(head: np.ndarray, masks: list[np.ndarray]) -> np.ndarray:
    """Replace torn specks left by the brow cut with the local forehead tone."""
    band = np.zeros(head.shape[:2], bool)
    for mask in masks:
        if mask.any():
            band |= cv2.dilate(mask.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
    if not band.any():
        return head
    return _fill_specks(head, band, limit=28)


def _fill_specks(head: np.ndarray, band: np.ndarray, *, limit: int, eye: np.ndarray | None = None) -> np.ndarray:
    """Copy the local median onto compact specks. Long strokes stay."""
    for _ in range(8):
        light = gates._lab(head[..., :3])[..., 0]
        speck = band & (head[..., 3] >= 250) & (np.abs(light - cv2.medianBlur(light.astype(np.float32), 5)) > 7)
        speck &= cv2.erode((head[..., 3] >= 250).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        if eye is not None:
            speck &= ~cv2.dilate(eye.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        count, labels, stats, _centres = cv2.connectedComponentsWithStats(speck.astype(np.uint8), 8)
        small = np.zeros(head.shape[:2], bool)
        for index in range(1, count):
            if stats[index][4] <= limit:
                small |= labels == index
        if not small.any():
            break
        median = cv2.medianBlur(head[..., :3], 5)
        head[small, :3] = median[small]
    return head


def _goatee_span(master: np.ndarray, eye_y: float, mid: float) -> tuple[int, int, int]:
    """Goatee start, tip and centre column. The suit below the chin is not the beard."""
    rgb = master[..., :3].astype(np.int16)
    dark = (master[..., 3] >= 200) & (rgb.max(axis=2) < 48)
    skin = (master[..., 3] >= 200) & (rgb[..., 0] > 50) & (rgb[..., 0] > rgb[..., 1] + 12)
    x_mid = int(round(mid))
    gap = 0
    started = False
    start = None
    centre = x_mid
    for y in range(int(eye_y + 160), min(master.shape[0] - 2, int(eye_y + 460))):
        xs = np.nonzero(dark[y, max(0, x_mid - 70): min(master.shape[1], x_mid + 70)])[0]
        span = 0 if xs.size == 0 else int(xs[-1] - xs[0])
        if start is None:
            if span < 6:
                gap += 1
                if gap >= 6:
                    started = True
            else:
                gap = 0
            if started and span >= 14:
                start = y
                centre = int(xs.mean()) + max(0, x_mid - 70)
                break
    if start is None:
        start = int(eye_y + 320)
        centre = x_mid
    # The eye midpoint can sit beside the goatee. Pick the column with a skin gap under the beard.
    best = None
    for column in range(centre - 36, centre + 37, 4):
        tip, skin_end = _chin_gap(dark, skin, start, column)
        if tip is None:
            continue
        score = (0 if skin_end is not None else 1, abs(column - centre), -tip)
        if best is None or score < best[0]:
            best = (score, column, tip, skin_end)
    if best is None:
        tip, skin_end = start + 80, start + 96
    else:
        _score, centre, tip, skin_end = best
    chin = (skin_end if skin_end is not None else tip) + 6
    # A long neck stays skin. Stop just under the chin point, above the suit.
    chin = min(chin, tip + 28)
    return start, tip, chin


def _chin_gap(dark: np.ndarray, skin: np.ndarray, start: int, column: int) -> tuple[int | None, int | None]:
    """Last beard row on this column, then the chin skin before the suit."""
    xa, xb = max(0, column - 8), min(dark.shape[1], column + 9)
    tip = None
    skin_end = None
    solid = 0
    gap = 0
    for y in range(start, min(dark.shape[0] - 1, start + 180)):
        dark_share = float(dark[y, xa:xb].mean())
        skin_share = float(skin[y, xa:xb].mean())
        if dark_share >= 0.55:
            solid += 1
            if gap == 0:
                tip = y
            elif solid >= 4 and skin_end is not None:
                break
        elif tip is not None and skin_share >= 0.45:
            gap += 1
            skin_end = y
            solid = 0
        elif tip is not None and gap >= 6:
            break
    if tip is None or tip < start + 24:
        return None, None
    return tip, skin_end


def split_body(master: np.ndarray, eye_y: float, mid: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Head stops at the chin. The neck and the suit stay on their own layers."""
    _start, _tip, chin = _goatee_span(master, eye_y, mid)
    head = master.copy()
    # A straight alpha cut across the chin reads as a seam. Fade the last rows instead.
    fade = 8
    start = min(head.shape[0], chin + 3)
    for step in range(fade):
        y = start + step
        if y >= head.shape[0]:
            break
        head[y, :, 3] = (head[y, :, 3].astype(np.uint16) * (fade - 1 - step) // fade).astype(np.uint8)
    head[min(head.shape[0], start + fade) :, :, 3] = 0
    torso = master.copy()
    torso[: max(0, chin - 42), :, 3] = 0
    neck = master.copy()
    neck[: max(0, chin - 16), :, 3] = 0
    neck[min(master.shape[0], chin + 56) :, :, 3] = 0
    if int((neck[..., 3] >= INK).sum()) < 80:
        neck = np.zeros_like(master)
    return head, torso, neck, chin


def lift_goatee(head: np.ndarray, eye_y: float, mid: float) -> tuple[np.ndarray, np.ndarray]:
    """Chin beard leaves the bare head, so the mouth seat is skin, and composites back on top."""
    start, tip, _chin = _goatee_span(head, eye_y, mid)
    rgb = head[..., :3].astype(np.int16)
    dark = (head[..., 3] >= 200) & (rgb.max(axis=2) < 55)
    band = np.zeros(head.shape[:2], bool)
    x0, x1 = max(0, int(mid - 110)), min(head.shape[1], int(mid + 110))
    band[max(0, start - 6): min(head.shape[0], tip + 8), x0:x1] = True
    beard = dark & band
    beard = cv2.morphologyEx(beard.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    count, labels, stats, centres = cv2.connectedComponentsWithStats(beard.astype(np.uint8), 8)
    keep = np.zeros(head.shape[:2], bool)
    best = None
    for index in range(1, count):
        if stats[index][4] < 40:
            continue
        if abs(float(centres[index][0]) - mid) > 80:
            continue
        if best is None or stats[index][4] > stats[best][4]:
            best = index
    if best is not None:
        keep = labels == best
    keep = cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & (head[..., 3] >= 200)
    layer = np.zeros_like(head)
    layer[keep] = head[keep]
    if keep.any():
        # The fill must not borrow the beard itself, or the chin keeps a dark diamond.
        avoid = cv2.dilate(keep.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        head = paint.cel_fill(head, keep, avoid=avoid)
        skin = skin_mask(head) & ~keep
        tone = np.median(head[..., :3][skin], axis=0) if skin.any() else np.array([150, 42, 38])
        dark_fill = keep & (head[..., :3].max(axis=2) < 70)
        if dark_fill.any():
            head[dark_fill, :3] = tone.astype(np.uint8)
            head[dark_fill, 3] = 255
    return head, layer


def _clear_mouth_zone(head: np.ndarray, eye_y: float, mid: float) -> np.ndarray:
    """Jaw shade beside the mouth is drawing, but a line darker than the gate allows is lifted to skin."""
    start, _tip, _chin = _goatee_span(head, eye_y, mid)
    y0, y1 = max(0, int(eye_y + 180)), min(head.shape[0], start - 2)
    x0, x1 = max(0, int(mid - 150)), min(head.shape[1], int(mid + 150))
    patch = head[y0:y1, x0:x1]
    if patch.size == 0:
        return head
    skin = skin_mask(head)[y0:y1, x0:x1]
    if int(skin.sum()) < 40:
        return head
    light = cv2.cvtColor(patch[..., :3], cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    level = float(np.median(light[skin]))
    dark = skin & (light < 0.66 * level)
    if not dark.any():
        return head
    tone = np.median(patch[..., :3][skin & ~dark], axis=0) if (skin & ~dark).any() else np.median(patch[..., :3][skin], axis=0)
    # Lift only the darkest stroke, and keep a little of the original shade.
    blend = patch[..., :3].astype(np.float32)
    blend[dark] = 0.35 * blend[dark] + 0.65 * tone
    patch[..., :3] = np.clip(blend, 0, 255).astype(np.uint8)
    head[y0:y1, x0:x1] = patch
    return head


def _sprite(array: np.ndarray) -> Sprite:
    return paint.crop(array)


def _skin_rgb(head: np.ndarray) -> tuple[int, int, int]:
    skin = skin_mask(head)
    if int(skin.sum()) < 40:
        return (168, 42, 38)
    return tuple(int(v) for v in np.median(head[..., :3][skin], axis=0))


def _lip_tones(skin: tuple[int, int, int]) -> dict[str, tuple[int, int, int, int]]:
    blank = np.zeros((8, 8, 4), np.uint8)
    tones = mouthset.tones(blank, skin)
    # Darker than the cheek so a thin smile rim still reads, still a red lip.
    lip = (
        min(168, max(96, int(skin[0] * 0.72))),
        max(14, int(skin[1] * 0.32)),
        max(12, int(skin[2] * 0.28)),
        255,
    )
    tones["lip"] = lip
    tones["outline"] = (max(28, lip[0] // 3), max(8, lip[1] // 3), max(8, lip[2] // 3), 255)
    tones["cavity"] = (max(22, lip[0] // 4), 8, 8, 255)
    tones["tongue"] = (min(200, lip[0] + 20), max(20, lip[1] - 4), max(18, lip[2] - 4), 255)
    return tones


def _draw_rest(name: str, lip_width: float, colours: dict[str, tuple[int, int, int, int]], squeeze: float) -> Image.Image:
    from products.aiwake.animator.asset_generator import _draw_ghibli_mouth_patch

    rest = {
        "smug_smile": "smug_smile",
        "stressed_grimace": "stressed_grimace",
        "smile": "smug_smile",
    }.get(name, "neutral")
    viseme = "E" if name == "surprised" else "X"
    drawn = mouthset.draw_expressions(lip_width, colours, squeeze=squeeze)
    if name in drawn:
        image = drawn[name]
    else:
        patch = _draw_ghibli_mouth_patch(
            viseme, plate_width=mouthset._REF_PLATE[0], plate_height=mouthset._REF_PLATE[1],
            organic=True, rest_state=rest, **{k: v for k, v in colours.items() if k != "lip"},
        )
        k = lip_width / (0.73 * patch.width)
        image = patch.resize((max(1, round(patch.width * k * squeeze)), max(1, round(patch.height * k))), Image.Resampling.LANCZOS)
        image = mouthset._seal(image)
    if name == "happy":
        # The library happy wedge settles into a downward grimace. A wider smile keeps the corners up.
        smile = _draw_rest("smile", lip_width * 1.10, colours, squeeze)
        return smile.resize(
            (max(1, round(smile.width * 1.04)), max(1, round(smile.height * 1.16))),
            Image.Resampling.LANCZOS,
        )
    if name == "sad":
        image = _drop_corners(image, 0.34)
    if name == "smile":
        image = _lift_corners(image, 0.28)
    elif name == "smug_smile":
        image = _lift_corners(image)
    if name == "surprised":
        image = _round_surprise(image, lip_width * squeeze)
    if name == "angry":
        image = _drop_corners(image, 0.28)
    if name == "stressed_grimace":
        image = _flatten_grimace(image)
    lip = colours.get("lip") or (154, 30, 27, 255)
    # The library mouth already carries the lip. A filled shield reads as a halo on the red cheek.
    image = _keep_lip_median(image, lip)
    return image


def _surprised_o(face_height: float, lip: tuple[int, int, int, int], squeeze: float) -> Image.Image:
    """Surprised mouth: a readable O, sized from the face so a side fit cannot collapse it."""
    height = max(22, int(round(0.092 * face_height)))
    width = max(18, int(round(height * 0.86 * squeeze)))
    canvas = np.zeros((height + 4, width + 4, 4), np.uint8)
    cy, cx = (height + 4) / 2.0, (width + 4) / 2.0
    rx, ry = width / 2.0, height / 2.0
    yy, xx = np.mgrid[0:canvas.shape[0], 0:canvas.shape[1]]
    outer = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
    inner = ((xx - cx) / max(4.0, rx * 0.58)) ** 2 + ((yy - cy) / max(4.0, ry * 0.56)) ** 2 <= 1.0
    canvas[outer] = (lip[0], lip[1], lip[2], 255)
    canvas[inner] = (22, 8, 10, 255)
    return Image.fromarray(canvas, "RGBA")


_SMILE_MOUTHS = {"smile", "happy", "smug_smile", "ironic", "angry", "stressed_grimace"}
_OPEN_MOUTHS = {"B", "C", "D", "E", "F", "G", "H"}


def _settle_mouth(image: Image.Image, lip: tuple[int, int, int, int], name: str) -> Image.Image:
    """Paint one lip colour and keep enough lip that every view shares the same median."""
    arr = np.asarray(image.convert("RGBA")).copy()
    ink = arr[..., 3] >= 80
    if int(ink.sum()) < 8:
        return image
    rgb = arr[..., :3].astype(np.int16)
    chroma = rgb.max(axis=2) - rgb.min(axis=2)
    teeth = ink & (rgb.max(axis=2) > 160) & (chroma < 50)
    if name in _SMILE_MOUTHS and int(teeth.sum()) >= 12:
        # Drop the filled shield. Keep the teeth and a lip thick enough to read on the red cheek.
        margin = 5 if name in {"smile", "happy", "smug_smile", "ironic"} else 7
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin * 2 + 1, margin * 2 + 1))
        near = cv2.dilate(teeth.astype(np.uint8), kernel).astype(bool)
        lip_mask = ink & ~teeth & near
        if int(lip_mask.sum()) < 16:
            lip_mask = near & ~teeth
        kept = np.zeros_like(arr)
        kept[teeth] = arr[teeth]
        kept[teeth, 3] = 255
        kept[lip_mask] = (lip[0], lip[1], lip[2], 255)
        arr = kept
        grow_to = 0.56 if name in {"smile", "happy", "smug_smile"} else 0.62
        for _ in range(12):
            drawn = arr[..., 3] >= 80
            rgb_now = arr[..., :3].astype(np.int16)
            chroma_now = rgb_now.max(axis=2) - rgb_now.min(axis=2)
            teeth_now = drawn & (rgb_now.max(axis=2) > 160) & (chroma_now < 50)
            lip_now = drawn & ~teeth_now
            if float(lip_now.sum()) / float(max(1, drawn.sum())) >= grow_to:
                break
            grown = cv2.dilate(drawn.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            rim = grown & ~drawn
            if not rim.any():
                break
            arr[rim] = (lip[0], lip[1], lip[2], 255)
        return Image.fromarray(arr, "RGBA")
    dist = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5)
    cavity = np.zeros(ink.shape, bool)
    if name in _OPEN_MOUTHS:
        cavity = ink & ~teeth & (dist > 2.5) & (rgb.max(axis=2) < 80)
        if int(cavity.sum()) < 12:
            cavity = ink & ~teeth & (dist > 3.0)
    lip_mask = ink & ~teeth & ~cavity
    arr[lip_mask, :3] = lip[:3]
    arr[lip_mask, 3] = 255
    if teeth.any():
        arr[teeth, 3] = 255
    # Lip pixels have to be the majority, or the front cavity and the side lip disagree.
    for _ in range(28):
        lip_mask = ink & ~teeth & ~cavity
        if float(lip_mask.sum()) / float(ink.sum()) >= 0.52 or not cavity.any():
            break
        eroded = cv2.erode(cavity.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        ring = cavity & ~eroded
        if not ring.any():
            break
        arr[ring, :3] = lip[:3]
        cavity = eroded
    if cavity.any():
        arr[cavity] = (22, 8, 10, 255)
        dark = (arr[..., 3] >= 80) & (arr[..., :3].max(axis=2) < 55)
        count, labels, stats, _centres = cv2.connectedComponentsWithStats(dark.astype(np.uint8), 8)
        if count > 2:
            keep = 1 + int(np.argmax(stats[1:, 4]))
            extra = dark & (labels != keep)
            arr[extra, :3] = lip[:3]
            arr[extra, 3] = 255
    arr[~ink, 3] = 0
    drawn = arr[..., 3] >= 80
    count, labels, stats, _centres = cv2.connectedComponentsWithStats(drawn.astype(np.uint8), 8)
    if count > 2:
        keep = 1 + int(np.argmax(stats[1:, 4]))
        arr[labels != keep, 3] = 0
    return Image.fromarray(arr, "RGBA")


def _keep_lip_median(image: Image.Image, lip: tuple[int, int, int, int]) -> Image.Image:
    """Enough lip pixels that the mouth median stays in the lip palette, not the teeth."""
    arr = np.asarray(image.convert("RGBA")).copy()
    ink = arr[..., 3] >= 40
    if int(ink.sum()) < 12:
        return image
    rgb = arr[..., :3].astype(np.int16)
    chroma = rgb.max(axis=2) - rgb.min(axis=2)
    teeth = ink & (rgb.max(axis=2) > 175) & (chroma < 40)
    # Only a real open cavity stays dark. A closed lip is recoloured even when the stroke is deep red.
    cavity = ink & (rgb.max(axis=2) < 36) & (int(ink.sum()) > 400)
    body = ink & ~teeth & ~cavity
    if body.any():
        arr[body, 0] = np.clip(np.maximum(arr[body, 0], lip[0]), 0, 190)
        arr[body, 1] = np.minimum(arr[body, 1], lip[1])
        arr[body, 2] = np.minimum(arr[body, 2], lip[2])
    return Image.fromarray(arr, "RGBA")


def _drop_corners(image: Image.Image, amount: float = 0.28) -> Image.Image:
    """Sad mouth: both corners sit below the middle."""
    arr = np.asarray(image.convert("RGBA"))
    h, w = arr.shape[:2]
    map_x = np.zeros((h, w), np.float32)
    map_y = np.zeros((h, w), np.float32)
    for y in range(h):
        for x in range(w):
            t = abs((x / max(1, w - 1)) - 0.5) * 2
            map_x[y, x] = x
            map_y[y, x] = y - amount * t * h
    warped = cv2.remap(arr, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return Image.fromarray(warped, "RGBA")


def _flatten_grimace(image: Image.Image) -> Image.Image:
    """A tense grimace stays a thin, nearly level mouth."""
    box = image.getchannel("A").point(lambda a: 255 if a >= 40 else 0).getbbox()
    if box is None:
        return image
    width = max(8, box[2] - box[0])
    height = max(4, int(round(width * 0.22)))
    crop = image.crop(box).resize((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (width + 4, height + 4), (0, 0, 0, 0))
    canvas.paste(crop, (2, 2), crop)
    return canvas


def _lift_corners(image: Image.Image, amount: float = 0.18) -> Image.Image:
    arr = np.asarray(image.convert("RGBA"))
    h, w = arr.shape[:2]
    map_x = np.zeros((h, w), np.float32)
    map_y = np.zeros((h, w), np.float32)
    for y in range(h):
        for x in range(w):
            t = abs((x / max(1, w - 1)) - 0.5) * 2
            map_x[y, x] = x
            map_y[y, x] = y + amount * t * h
    warped = cv2.remap(arr, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return Image.fromarray(warped, "RGBA")


def _round_surprise(image: Image.Image, width: float) -> Image.Image:
    hole = mouthset._round_open(max(16, int(width * 0.42)))
    canvas = Image.new("RGBA", (max(image.width, hole.width), max(image.height, hole.height)), (0, 0, 0, 0))
    canvas.paste(hole, ((canvas.width - hole.width) // 2, (canvas.height - hole.height) // 2), hole)
    return canvas


def _seat_sprite(image: Image.Image, seat: tuple[float, float], turn: float) -> Sprite:
    turned = image.rotate(turn, Image.Resampling.BICUBIC, expand=True) if abs(turn) > 0.4 else image
    box = turned.getchannel("A").point(lambda a: 255 if a >= 40 else 0).getbbox()
    if box is None:
        return Sprite(turned, int(seat[0] - turned.width / 2), int(seat[1] - turned.height / 2))
    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2
    return Sprite(turned, int(round(seat[0] - cx)), int(round(seat[1] - cy)))


def draw_mouths(view: View, squeeze: float) -> View:
    face = view.face
    marks = gates.face_landmarks(view)
    if face is None or marks is None:
        raise RuntimeError(f"{view.name}: no nose-chin seat")
    skin = _skin_rgb(view.head_canvas)
    colours = _lip_tones(skin)
    lip_width = max(34.0, (0.40 if view.name == "front" else 0.28) * marks["width"])
    viseme_art = mouthset.draw_set(lip_width, colours, squeeze=squeeze)
    lip = colours.get("lip")
    if lip:
        viseme_art = {code: _keep_lip_median(image, lip) for code, image in viseme_art.items()}
    seat = (marks["seatX"], marks["seatY"])
    turn = marks["tilt"]
    face_h = max(80.0, marks["chinY"] - (view.face.eye_line if view.face else marks["noseY"] - 80))
    capped = {}
    for code, image in viseme_art.items():
        limit = contract.LIMITS.mouth_open[code] * face_h * 0.92
        capped[code] = mouthset._fit_ink_height(image, limit) if image.getchannel("A").getbbox() else image
    floor = max(6, int(round((0.026 if view.name == "front" else 0.014) * face_h)))
    for code, image in list(capped.items()):
        grown = _trim_mouth(_thicken(image, floor if code in "XA" else max(6, floor - 2)))
        limit = contract.LIMITS.mouth_open[code] * face_h * 0.90
        capped[code] = mouthset._fit_ink_height(grown, limit) if grown.getchannel("A").getbbox() else grown
    visemes = {code: _seat_sprite(capped[code], seat, turn) for code in contract.VISEMES}
    smile = _seat_sprite(_trim_mouth(_thicken(_draw_rest("smile", lip_width, colours, squeeze), floor)), seat, turn)
    visemes["smile"] = smile
    expressions = {}
    for name in EXPRESSION_MOUTHS:
        drawn = _trim_mouth(_thicken(_draw_rest(name, lip_width, colours, squeeze), floor))
        limit = 0.22 * face_h if name in {"happy", "surprised"} else 0.16 * face_h
        expressions[name] = _seat_sprite(mouthset._fit_ink_height(drawn, limit), seat, turn)
    document = dict(view.document)
    document.setdefault("mouthQA", {})["mouthless"] = True
    document["mouthQA"]["anchor"] = [round(seat[0], 1), round(seat[1], 1)]
    seated = View(view.name, view.size, view.layers, visemes, expressions, view.source, view.eyes_track, document)
    placed = _square_mouths(_hold_along(repair.place_mouth(seated)))
    return _fit_side_mouths(placed)


def _fit_side_mouths(view: View) -> View:
    """Three-quarter mouths stay inside the cheek after they turn with the face."""
    if view.name == "front" or view.face is None:
        return view
    face = view.face
    skin = gates.skin_mask(view)
    dist = cv2.distanceTransform(skin.astype(np.uint8), cv2.DIST_L2, 5)
    margin = max(2.0, contract.LIMITS.mouth_edge * face.height)

    def fitted(sprite: Sprite) -> Sprite:
        if sprite.box is None:
            return sprite
        current = sprite
        for _ in range(8):
            drawn = current.mask(view.size)
            share = (current.box[3] - current.box[1]) / face.height
            limit = 0.055 if (sprite.box[3] - sprite.box[1]) <= (view.mouth("X").box[3] - view.mouth("X").box[1] + 2) else 0.18
            if drawn.any() and float(dist[drawn].min()) >= margin and share <= limit:
                break
            cx = (current.box[0] + current.box[2]) / 2
            cy = (current.box[1] + current.box[3]) / 2
            # Keep the three-quarter mouth readable. Shrink width first so the seat stays.
            wide = current.image.width > 0.72 * sprite.image.width
            scale_x = 0.94 if wide else 0.97
            scale_y = 0.98 if wide else 0.94
            image = current.image.resize(
                (max(1, round(current.image.width * scale_x)), max(1, round(current.image.height * scale_y))),
                Image.Resampling.LANCZOS,
            )
            current = Sprite(image, int(round(cx - image.width / 2)), int(round(cy - image.height / 2)))
        return current

    visemes = {name: fitted(sprite) for name, sprite in view.visemes.items()}
    expressions = {name: fitted(sprite) for name, sprite in view.expressions.items()}
    marks = gates.face_landmarks(view)
    if marks is not None:
        def reseat(sprite: Sprite) -> Sprite:
            if sprite.box is None:
                return sprite
            cx = (sprite.box[0] + sprite.box[2]) / 2
            cy = (sprite.box[1] + sprite.box[3]) / 2
            return Sprite(sprite.image, sprite.x + int(round(marks["seatX"] - cx)), sprite.y + int(round(marks["seatY"] - cy)))
        visemes = {name: reseat(sprite) for name, sprite in visemes.items()}
        expressions = {name: reseat(sprite) for name, sprite in expressions.items()}
    # Speech still has to open past the rest mouth after the fit.
    rest, wide = visemes.get("X"), visemes.get("D")
    if rest and wide and rest.box and wide.box:
        need = rest.box[3] - rest.box[1] + int(round(0.065 * face.height))
        if wide.box[3] - wide.box[1] < need:
            scale = need / max(1, wide.box[3] - wide.box[1])
            cx = (wide.box[0] + wide.box[2]) / 2
            cy = (wide.box[1] + wide.box[3]) / 2
            image = wide.image.resize((max(1, round(wide.image.width * scale)), max(1, round(wide.image.height * scale))), Image.Resampling.LANCZOS)
            visemes["D"] = Sprite(image, int(round(cx - image.width / 2)), int(round(cy - image.height / 2)))
    return _inset_side_mouths(View(view.name, view.size, view.layers, visemes, expressions, view.source, view.eyes_track, view.document))


def _inset_side_mouths(view: View) -> View:
    """Shift every mouth together when one sits on the cheek edge, so the viseme centres stay put."""
    if view.name == "front" or view.face is None:
        return view
    face = view.face
    skin = gates.skin_mask(view)
    dist = cv2.distanceTransform(skin.astype(np.uint8), cv2.DIST_L2, 5)
    margin = max(2.0, contract.LIMITS.mouth_edge * face.height) + 0.8
    closest = None
    for sprite in list(view.visemes.values()) + list(view.expressions.values()):
        drawn = sprite.mask(view.size)
        if not drawn.any():
            continue
        ys, xs = np.nonzero(drawn)
        index = int(np.argmin(dist[ys, xs]))
        gap = float(dist[ys[index], xs[index]])
        if closest is None or gap < closest[0]:
            closest = (gap, int(xs[index]), int(ys[index]))
    if closest is None or closest[0] >= margin:
        return view
    grad_x = cv2.Sobel(dist, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(dist, cv2.CV_32F, 0, 1, ksize=3)
    gx, gy = float(grad_x[closest[2], closest[1]]), float(grad_y[closest[2], closest[1]])
    norm = max(1e-3, float(np.hypot(gx, gy)))
    step = int(np.ceil(margin - closest[0])) + 1
    dx = int(round(step * gx / norm))
    dy = int(round(step * gy / norm))
    if dx == 0 and dy == 0:
        dx = 1 if view.look < 0 else -1

    def moved(sprite: Sprite) -> Sprite:
        return Sprite(sprite.image, sprite.x + dx, sprite.y + dy)

    return View(
        view.name, view.size, view.layers,
        {name: moved(sprite) for name, sprite in view.visemes.items()},
        {name: moved(sprite) for name, sprite in view.expressions.items()},
        view.source, view.eyes_track, view.document,
    )


def _square_mouths(view: View) -> View:
    """Turn each mouth onto the nose-chin axis of this view."""
    marks = gates.face_landmarks(view)
    if marks is None:
        return view

    def turned(sprite: Sprite) -> Sprite:
        angle = gates.mouth_angle(sprite)
        if angle is None or sprite.box is None:
            return sprite
        delta = angle - marks["tilt"]
        if abs(delta) <= 3:
            return sprite
        ink_x = (sprite.box[0] + sprite.box[2]) / 2
        ink_y = (sprite.box[1] + sprite.box[3]) / 2
        image = sprite.image.rotate(delta, Image.Resampling.BICUBIC, expand=True)
        return Sprite(image, int(round(ink_x - image.width / 2)), int(round(ink_y - image.height / 2)))

    visemes = {name: turned(sprite) for name, sprite in view.visemes.items()}
    expressions = {name: turned(sprite) for name, sprite in view.expressions.items()}
    return View(view.name, view.size, view.layers, visemes, expressions, view.source, view.eyes_track, view.document)


def _trim_mouth(image: Image.Image) -> Image.Image:
    """Keep the drawn mouth. The filled lip shield around an open smile is not part of the sprite."""
    arr = np.asarray(image.convert("RGBA")).copy()
    ink = arr[..., 3] >= 80
    if int(ink.sum()) < 8:
        arr[..., 3] = 0
        return Image.fromarray(arr, "RGBA")
    rgb = arr[..., :3].astype(np.int16)
    chroma = rgb.max(axis=2) - rgb.min(axis=2)
    teeth = ink & (rgb.max(axis=2) > 170) & (chroma < 55)
    ys, xs = np.nonzero(ink)
    ink_h = int(ys.max() - ys.min() + 1)
    ink_w = int(xs.max() - xs.min() + 1)
    # A closed mouth is a short stroke. Keep the whole lip, including the dark edge.
    if int(teeth.sum()) < 12 and ink_h <= max(16, int(0.34 * ink_w)):
        arr[~ink, 3] = 0
        arr[arr[..., 3] < 80, 3] = 0
        return _feather_mouth(Image.fromarray(arr, "RGBA"))
    dist = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5)
    rim = ink & (dist <= 2.0)
    rim_green = float(np.median(rgb[..., 1][rim])) if rim.any() else 40.0
    cavity = ink & ~teeth & ((rgb.max(axis=2) < 55) | (rgb[..., 1] < rim_green - 6))
    if int(teeth.sum()) >= 12 and int(cavity.sum()) < 0.12 * int(ink.sum()):
        # Smile and happy: drop the long shield, keep a lip around the teeth.
        margin = 5
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin * 2 + 1, margin * 2 + 1))
        keep = ink & cv2.dilate(teeth.astype(np.uint8), kernel).astype(bool)
    elif int(cavity.sum()) >= 20:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        keep = ink & cv2.dilate((teeth | cavity).astype(np.uint8), kernel).astype(bool)
        # The lip rim stays even when it is lighter than the cavity.
        keep |= ink & cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    else:
        keep = ink
    if int(keep.sum()) < 12:
        keep = ink
    arr[~keep, 3] = 0
    arr[arr[..., 3] < 80, 3] = 0
    return _feather_mouth(Image.fromarray(arr, "RGBA"))


def _feather_mouth(image: Image.Image) -> Image.Image:
    """A mouth edge keeps a soft alpha rim. A hard cut from clear to opaque fails the alias gate."""
    arr = np.asarray(image.convert("RGBA")).copy()
    if int((arr[..., 3] >= 16).sum()) < 8:
        return image
    soft = cv2.GaussianBlur(arr[..., 3], (0, 0), 0.7)
    arr[..., 3] = np.maximum(arr[..., 3], soft)
    # Keep the rim partial so the edge is not a hard step.
    rim = (arr[..., 3] >= 240) & ~cv2.erode((arr[..., 3] >= 240).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    arr[rim, 3] = 210
    return Image.fromarray(arr, "RGBA")


def _lip_rim(image: Image.Image, lip: tuple[int, int, int, int]) -> Image.Image:
    """A clenched mouth keeps a red lip around the teeth."""
    arr = np.asarray(image.convert("RGBA")).copy()
    ink = arr[..., 3] >= 80
    if int(ink.sum()) < 8:
        return image
    rgb = arr[..., :3].astype(np.int16)
    chroma = rgb.max(axis=2) - rgb.min(axis=2)
    teeth = ink & (rgb.max(axis=2) > 170) & (chroma < 55)
    if float(teeth.sum()) / float(ink.sum()) < 0.28:
        return image
    rim = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~ink
    arr[rim] = (lip[0], lip[1], lip[2], 255)
    edge = ink & ~teeth & cv2.dilate(teeth.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    arr[edge, :3] = (lip[0], lip[1], lip[2])
    return Image.fromarray(arr, "RGBA")


def _shift_layer(layer: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Move a full-canvas layer. Empty pixels stay transparent."""
    out = np.zeros_like(layer)
    height, width = layer.shape[:2]
    y0, y1 = max(0, dy), min(height, height + dy)
    x0, x1 = max(0, dx), min(width, width + dx)
    src_y0, src_y1 = max(0, -dy), min(height, height - dy)
    src_x0, src_x1 = max(0, -dx), min(width, width - dx)
    if y1 > y0 and x1 > x0:
        out[y0:y1, x0:x1] = layer[src_y0:src_y1, src_x0:src_x1]
    return out


def _polish_mouths(view: View) -> View:
    """Recolour, trim and cap mouths after the side fit, using the measured face."""
    face = view.face
    if face is None:
        return view
    skin = _skin_rgb(view.head_canvas)
    lip = _lip_tones(skin)["lip"]

    squeeze = 1.0 if view.name == "front" else 0.92

    def polish(sprite: Sprite, key: str, name: str) -> Sprite:
        if name == "surprised":
            image = _surprised_o(face.height, lip, squeeze)
        else:
            image = _trim_mouth(sprite.image)
            image = _settle_mouth(image, lip, name)
            limit = contract.LIMITS.mouth_open.get(key, contract.LIMITS.mouth_open["rest"]) * face.height * 0.92
            if image.getchannel("A").getbbox():
                image = mouthset._fit_ink_height(image, limit)
                image = _settle_mouth(image, lip, name)
        box = image.getchannel("A").point(lambda a: 255 if a >= 40 else 0).getbbox()
        if box is None or sprite.box is None:
            return Sprite(image, sprite.x, sprite.y)
        cx = (sprite.box[0] + sprite.box[2]) / 2
        cy = (sprite.box[1] + sprite.box[3]) / 2
        return Sprite(image, int(round(cx - (box[0] + box[2]) / 2)), int(round(cy - (box[1] + box[3]) / 2)))

    visemes = {
        name: polish(sprite, name if name in contract.LIMITS.mouth_open else "rest", name)
        for name, sprite in view.visemes.items()
    }
    expressions = {name: polish(sprite, "rest", name) for name, sprite in view.expressions.items()}
    polished = View(view.name, view.size, view.layers, visemes, expressions, view.source, view.eyes_track, view.document)
    shaped = _shape_emotions(polished)
    return _feather_view(_align_visemes(_open_speech(shaped)))


def _corner_ends(sprite: Sprite) -> tuple[float, float] | None:
    """How far each end sits below the middle. Positive is downward."""
    arr = np.asarray(sprite.image.convert("RGBA"))
    drawn = arr[..., 3] >= 40
    ys, xs = np.nonzero(drawn)
    if xs.size < 8:
        return None
    left = ys[xs <= np.percentile(xs, 18)]
    right = ys[xs >= np.percentile(xs, 82)]
    mid = ys[(xs >= np.percentile(xs, 40)) & (xs <= np.percentile(xs, 60))]
    if left.size == 0 or right.size == 0 or mid.size == 0:
        return None
    centre = float(np.median(mid))
    return float(np.median(left) - centre), float(np.median(right) - centre)


def _curve_mouth(sprite: Sprite, lip: tuple[int, int, int, int], angle: float, *, drop: bool) -> Sprite:
    """A frown or a smile drawn on the rest-mouth axis, used when a side fit flattens the library shape."""
    box = sprite.box
    width = 28 if box is None else max(22, box[2] - box[0])
    height = max(8, int(round(width * 0.34)))
    canvas = Image.new("RGBA", (width + 10, height + 10), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    points = []
    for i in range(width):
        t = i / max(1, width - 1)
        bend = (2 * t - 1) ** 2
        y = 4 + (height - 2) * (bend if drop else 1 - bend)
        points.append((5 + i, y))
    draw.line(points, fill=(lip[0], lip[1], lip[2], 255), width=4)
    image = canvas.rotate(-angle, Image.Resampling.BICUBIC, expand=True) if abs(angle) > 0.4 else canvas
    ink = image.getchannel("A").point(lambda a: 255 if a >= 40 else 0).getbbox()
    if ink is None or box is None:
        return Sprite(image, sprite.x, sprite.y)
    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2
    return Sprite(image, int(round(cx - (ink[0] + ink[2]) / 2)), int(round(cy - (ink[1] + ink[3]) / 2)))


def _shape_emotions(view: View) -> View:
    """Keep smile and happy turned up, and sad and angry turned down, on the mouth axis."""
    marks = gates.face_landmarks(view)
    tilt = 0.0 if marks is None else float(marks["tilt"])

    def reseat(image: Image.Image, sprite: Sprite) -> Sprite:
        box = image.getchannel("A").point(lambda a: 255 if a >= 40 else 0).getbbox()
        if box is None or sprite.box is None:
            return Sprite(image, sprite.x, sprite.y)
        cx = (sprite.box[0] + sprite.box[2]) / 2
        cy = (sprite.box[1] + sprite.box[3]) / 2
        return Sprite(image, int(round(cx - (box[0] + box[2]) / 2)), int(round(cy - (box[1] + box[3]) / 2)))

    def warp(sprite: Sprite, turn: float, drop: bool, name: str) -> Sprite:
        image = sprite.image
        if abs(turn) > 0.4:
            image = image.rotate(-turn, Image.Resampling.BICUBIC, expand=True)
        image = _drop_corners(image, 0.32 if name == "sad" else 0.22) if drop else _lift_corners(
            image, 0.18 if name == "happy" else 0.12,
        )
        if abs(turn) > 0.4:
            image = image.rotate(turn, Image.Resampling.BICUBIC, expand=True)
        return reseat(image, sprite)

    rest_angle = gates.mouth_angle(view.visemes.get("X"))
    axis = tilt if rest_angle is None else float(rest_angle)
    lip = _lip_tones(_skin_rgb(view.head_canvas))["lip"]

    def shaped(sprite: Sprite, name: str) -> Sprite:
        # Smiles keep the library drawing, including teeth. A side fit turns sad into a slash, so sad is redrawn as a frown on the mouth axis.
        if name != "sad":
            return sprite
        rest = view.visemes.get("X", sprite)
        best = None
        best_score = -1e9
        for angle in (axis, -axis, tilt, -tilt, 0.0):
            candidate = _curve_mouth(rest, lip, float(angle), drop=True)
            score = devil_gates._corner_delta(candidate, tilt)
            tall = devil_gates._aspect(candidate, tilt)
            if score is None or tall is None or tall >= 0.7:
                continue
            if score > best_score:
                best, best_score = candidate, float(score)
        if best is not None and best_score > 0.8:
            return best
        return _curve_mouth(rest, lip, float(axis), drop=True)

    visemes = {name: shaped(sprite, name) for name, sprite in view.visemes.items()}
    expressions = {name: shaped(sprite, name) for name, sprite in view.expressions.items()}
    return View(view.name, view.size, view.layers, visemes, expressions, view.source, view.eyes_track, view.document)


def _open_speech(view: View) -> View:
    """Side speech has to open past the rest mouth. The cheek fit can flatten D."""
    face, rest, wide = view.face, view.visemes.get("X"), view.visemes.get("D")
    if face is None or rest is None or wide is None or rest.box is None or wide.box is None:
        return view
    gain = ((wide.box[3] - wide.box[1]) - (rest.box[3] - rest.box[1])) / face.height
    if gain >= 0.068:
        return view
    # A taller D walks onto the three-quarter cheek. Shorten the rest mouth instead.
    need = (wide.box[3] - wide.box[1]) - 0.070 * face.height
    floor = max(contract.LIMITS.mouth_min_px + 3, int(round(0.020 * face.height)))
    target = max(floor, int(round(need)))
    current = rest.box[3] - rest.box[1]
    if target >= current:
        return view
    scale = target / max(1, current)
    image = rest.image.resize(
        (rest.image.width, max(1, round(rest.image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    cx = (rest.box[0] + rest.box[2]) / 2
    cy = (rest.box[1] + rest.box[3]) / 2
    box = image.getchannel("A").point(lambda a: 255 if a >= 40 else 0).getbbox()
    if box is None:
        return view
    placed = Sprite(image, int(round(cx - (box[0] + box[2]) / 2)), int(round(cy - (box[1] + box[3]) / 2)))
    visemes = dict(view.visemes)
    visemes["X"] = placed
    return View(view.name, view.size, view.layers, visemes, view.expressions, view.source, view.eyes_track, view.document)


def _raise_thin_mouths(view: View) -> View:
    """A side mouth under 0.015 F is a line. Give every thin mouth a lip."""
    face = view.face
    if face is None:
        return view
    floor = max(contract.LIMITS.mouth_min_px + 4, int(round(0.018 * face.height)))

    def raised(sprite: Sprite) -> Sprite:
        if sprite.box is None:
            return sprite
        current = sprite
        for _ in range(4):
            if current.box is None:
                return current
            height = current.box[3] - current.box[1]
            if height >= floor:
                return current
            scale = (floor + 1) / max(1, height)
            image = current.image.resize(
                (current.image.width, max(1, round(current.image.height * scale))),
                Image.Resampling.LANCZOS,
            )
            box = image.getchannel("A").point(lambda a: 255 if a >= 128 else 0).getbbox()
            if box is None:
                return current
            cx = (current.box[0] + current.box[2]) / 2
            cy = (current.box[1] + current.box[3]) / 2
            current = Sprite(image, int(round(cx - (box[0] + box[2]) / 2)), int(round(cy - (box[1] + box[3]) / 2)))
        return current

    visemes = {name: raised(sprite) for name, sprite in view.visemes.items()}
    expressions = {name: raised(sprite) for name, sprite in view.expressions.items()}
    return View(view.name, view.size, view.layers, visemes, expressions, view.source, view.eyes_track, view.document)


def _grain_mouth_skin(view: View) -> View:
    """Put cheek grain back where the mouth fill smoothed the skin."""
    head = repair.grain_mouth(view, view.head_canvas.copy())
    if np.array_equal(head, view.head_canvas):
        return view
    return _replace_head(view, head)


def _feather_view(view: View) -> View:
    """Every mouth sprite keeps a soft edge after the last resize."""
    def feather(sprite: Sprite) -> Sprite:
        image = _feather_mouth(sprite.image)
        return Sprite(image, sprite.x, sprite.y)

    visemes = {name: feather(sprite) for name, sprite in view.visemes.items()}
    expressions = {name: feather(sprite) for name, sprite in view.expressions.items()}
    return View(view.name, view.size, view.layers, visemes, expressions, view.source, view.eyes_track, view.document)


def _align_visemes(view: View) -> View:
    """Every viseme, including the smile, shares one image centre so the anchors gate holds."""
    ref = view.visemes.get("X")
    if ref is None:
        return view
    rcx = ref.x + ref.image.width / 2
    rcy = ref.y + ref.image.height / 2
    visemes = {}
    for name, sprite in view.visemes.items():
        cx = sprite.x + sprite.image.width / 2
        cy = sprite.y + sprite.image.height / 2
        visemes[name] = Sprite(
            sprite.image,
            sprite.x + int(round(rcx - cx)),
            sprite.y + int(round(rcy - cy)),
        )
    return View(view.name, view.size, view.layers, visemes, view.expressions, view.source, view.eyes_track, view.document)


def _thicken(image: Image.Image, floor: int) -> Image.Image:
    box = image.getchannel("A").point(lambda a: 255 if a >= 40 else 0).getbbox()
    if box is None or box[3] - box[1] >= floor:
        return image
    scale = floor / max(1, box[3] - box[1])
    grown = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
    return grown


def _hold_along(view: View) -> View:
    """Keep the mouth on the nose-chin seat and inside the eye-to-chin band."""
    face = view.face
    marks = gates.face_landmarks(view)
    if face is None or face.mouth is None or marks is None:
        return view
    low = face.eye_line + 0.545 * face.height
    high = face.eye_line + 0.72 * face.height
    target = float(np.clip(face.mouth[1], low, high))
    # Stay on the seat when the seat already sits in the band.
    if low <= marks["seatY"] <= high:
        target = marks["seatY"]
    elif marks["seatY"] < low:
        target = min(low, marks["seatY"] + 0.028 * marks["width"])
    dy = int(round(target - face.mouth[1]))
    if dy == 0:
        return view
    visemes = {name: Sprite(sprite.image, sprite.x, sprite.y + dy) for name, sprite in view.visemes.items()}
    expressions = {name: Sprite(sprite.image, sprite.x, sprite.y + dy) for name, sprite in view.expressions.items()}
    return View(view.name, view.size, view.layers, visemes, expressions, view.source, view.eyes_track, view.document)


def lids_for(
    view_size: tuple[int, int],
    boxes: list[tuple[int, int, int, int]],
    opening: np.ndarray,
    skin: tuple[int, int, int],
    unit: float,
    head: np.ndarray,
    white: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    ink = (28, 16, 16)
    # Cover the lid margin too. The socket is the opening; the painted lash sits just outside it.
    cover = cv2.dilate(opening.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    shut = cv2.dilate(opening.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(bool)
    half = paint.lids(view_size, cover, boxes, skin, ink, unit, 0.55)
    closed = paint.lids(view_size, shut, boxes, skin, ink, unit, 1.0)
    half = _shade_lids(half, cover, boxes, head, skin, ink, lash=True, closed=False)
    closed = _shade_lids(closed, shut, boxes, head, skin, ink, lash=True, closed=True)
    closed = _cover_lid(closed, shut, boxes, head, skin)
    closed = _hide_sclera(closed, shut, boxes, head, skin, ink)
    if white is not None:
        closed = _cover_sclera_corners(closed, white, boxes, head, skin)
    return half, closed


def _cover_sclera_corners(
    canvas: np.ndarray,
    white: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    head: np.ndarray,
    fallback: tuple[int, int, int],
) -> np.ndarray:
    """Paint lid skin over sclera the closed lid does not reach, without squaring the lid."""
    out = canvas.copy()
    leak = (white[..., 3] >= 24) & (out[..., 3] < 220)
    if not leak.any():
        return out
    leak = cv2.dilate(leak.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    for box in boxes:
        tone = _eye_skin(head, white[..., 3] >= 24, box, fallback)
        x0, y0, x1, y1 = box
        region = np.zeros(leak.shape, bool)
        region[max(0, y0 - 6):min(leak.shape[0], y1 + 8), max(0, x0 - 8):min(leak.shape[1], x1 + 8)] = True
        hit = leak & region
        if hit.any():
            out[hit, :3] = tone
            out[hit, 3] = 255
    return out


def _eye_skin(head: np.ndarray, opening: np.ndarray, box: tuple[int, int, int, int], fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    """Median lid skin just outside one eye, so the closed lid follows the painted shading."""
    x0, y0, x1, y1 = box
    pad = max(8, (y1 - y0) // 2)
    ya, yb = max(0, y0 - pad), min(head.shape[0], y1 + pad)
    xa, xb = max(0, x0 - pad), min(head.shape[1], x1 + pad)
    patch = head[ya:yb, xa:xb]
    local = opening[ya:yb, xa:xb]
    ring = cv2.dilate(local.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool) & ~local
    rgb = patch[..., :3].astype(np.int16)
    skin = (
        ring
        & (patch[..., 3] >= 250)
        & (rgb[..., 0] > 70)
        & (rgb[..., 0] > rgb[..., 1] + 12)
        & (rgb.max(axis=2) < 200)
    )
    if int(skin.sum()) < 8:
        return fallback
    median = np.median(patch[..., :3][skin], axis=0)
    return int(median[0]), int(median[1]), int(median[2])


def _shade_lids(
    canvas: np.ndarray,
    opening: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    head: np.ndarray,
    fallback: tuple[int, int, int],
    ink: tuple[int, int, int],
    *,
    lash: bool,
    closed: bool,
) -> np.ndarray:
    """Recolour each lid from the skin beside that eye and draw the lash."""
    out = canvas.copy()
    for box in boxes:
        x0, y0, x1, y1 = box
        tone = _eye_skin(head, opening, box, fallback)
        region = np.zeros(opening.shape, bool)
        region[max(0, y0 - 6):min(opening.shape[0], y1 + 8), max(0, x0 - 6):min(opening.shape[1], x1 + 6)] = True
        lid = (out[..., 3] >= 40) & region
        dark = lid & (out[..., :3].max(axis=2) < 70)
        paint_mask = lid & ~dark
        if paint_mask.any():
            out[paint_mask, :3] = tone
            out[paint_mask, 3] = 255
        if not lash:
            continue
        columns = np.nonzero(opening[max(0, y0):min(opening.shape[0], y1 + 1), max(0, x0):min(opening.shape[1], x1 + 1)].any(axis=0))[0]
        if columns.size < 4:
            continue
        xs = columns + max(0, x0)
        edge_y = []
        for x in xs:
            ys = np.nonzero(opening[:, x])[0]
            if ys.size == 0:
                edge_y.append((y0 + y1) / 2)
            elif closed:
                edge_y.append(float(ys.mean()))
            else:
                edge_y.append(float(ys.min() + 0.55 * (ys.max() - ys.min())))
        share = (xs - xs[0]) / max(1, xs[-1] - xs[0])
        curve = np.polyval(np.polyfit(share, edge_y, 2), share)
        for x, y in zip(xs, curve):
            yy = int(round(y))
            for dy in (-1, 0, 1):
                if 0 <= yy + dy < out.shape[0]:
                    out[yy + dy, int(x)] = (*ink, 255)
    return out


def _hide_sclera(
    canvas: np.ndarray,
    opening: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    head: np.ndarray,
    fallback: tuple[int, int, int],
    ink: tuple[int, int, int],
) -> np.ndarray:
    """Any pale eye white left inside the closed lid becomes lid skin."""
    out = canvas.copy()
    rgb = out[..., :3].astype(np.int16)
    pale = (out[..., 3] >= 40) & (rgb.max(axis=2) > 120) & ((rgb.max(axis=2) - rgb.min(axis=2)) < 55)
    for box in boxes:
        tone = _eye_skin(head, opening, box, fallback)
        x0, y0, x1, y1 = box
        region = np.zeros(opening.shape, bool)
        region[max(0, y0 - 16):min(opening.shape[0], y1 + 16), max(0, x0 - 18):min(opening.shape[1], x1 + 18)] = True
        hit = pale & region
        if hit.any():
            out[hit, :3] = tone
            out[hit, 3] = 255
        # Keep the lash after the fill.
        dark = region & (out[..., 3] >= 40) & (out[..., :3].max(axis=2) < 70)
        if dark.any():
            out[dark, :3] = ink
    return out


def _cover_lid(
    canvas: np.ndarray,
    opening: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    head: np.ndarray,
    skin: tuple[int, int, int],
) -> np.ndarray:
    """Skin under the closed lash, so the eye white cannot show through."""
    under = np.zeros_like(canvas)
    for box in boxes:
        tone = _eye_skin(head, opening, box, skin)
        x0, y0, x1, y1 = box
        region = np.zeros(opening.shape, bool)
        region[max(0, y0 - 8):min(opening.shape[0], y1 + 8), max(0, x0 - 8):min(opening.shape[1], x1 + 8)] = True
        under[opening & region, :3] = tone
        under[opening & region, 3] = 255
    return paint.over(under, canvas)


def build_view(name: str, plate_path: Path, work: Path) -> None:
    cut = cut_plate(plate_path)
    master = frame_master(cut)
    rgba = _rgba(master)
    irises = find_irises(rgba)
    if len(irises) < 2:
        raise RuntimeError(f"{name}: expected two amber irises, found {len(irises)}")
    plate = rgba.copy()
    eye_y = float(np.mean([iris[1] for iris in irises]))
    mid = float(np.mean([iris[0] for iris in irises]))
    head, torso, neck, _chin = split_body(rgba, eye_y, mid)
    boxes = [_eye_box(head, iris) for iris in irises]
    iris_art = paint_iris_from_plate(plate, irises)
    head, eyes, meta = cut_eyes(head, irises)
    eyes["iris"] = iris_art
    brows = brow_masks(head, boxes)
    head, brow_layers = lift_brows(head, brows)
    head = _erase_lid_glare(head, brows, boxes)
    head, goatee = lift_goatee(head, eye_y, mid)
    head = _clear_mouth_zone(head, eye_y, mid)
    size = CANVAS
    opening = eyes["eye_socket"][..., 3] >= 128
    opening = cv2.morphologyEx(opening.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)
    skin = _skin_rgb(head)
    unit = max(40.0, (boxes[0][3] + boxes[-1][3]) / 2 - min(b[1] for b in boxes) + 80)
    # Face height is refined after the view is measured; lids use a generous unit.
    half, closed = lids_for(size, boxes, opening, skin, max(unit, 180.0), head, eyes["eye_white"])
    layers = {
        "torso": _sprite(torso),
        "head": _sprite(head),
        "eye_white": _sprite(eyes["eye_white"]),
        "iris": _sprite(eyes["iris"]),
        "eye_socket": _sprite(eyes["eye_socket"]),
        "eyes_half": _sprite(half),
        "eyes_closed": _sprite(closed),
        "brow_left": _sprite(brow_layers[0]),
        "brow_right": _sprite(brow_layers[1]),
    }
    if int((goatee[..., 3] >= INK).sum()) >= 40:
        layers["mustache"] = _sprite(goatee)
    if int((neck[..., 3] >= INK).sum()) >= 80:
        layers["neck"] = _sprite(neck)
    radius = min(item[2] for item in irises)
    narrow = min(box[2] - box[0] for box in boxes)
    document = {
        "canvas": {"w": size[0], "h": size[1]},
        "eyeRig": {
            "maxShift": [round(max(1.0, 0.42 * (narrow / 2 - radius)), 1), round(max(1.0, 0.28 * radius), 1)],
            "irises": meta["centres"],
        },
        "mouthQA": {"irises": [[c[0], c[1]] for c in meta["centres"]], "mouthless": True},
        # The angry turn grows the brow. The ceiling has to sit above the rest brow
        # or the rotated tip is pushed down into the eye.
        "humanEyes": {"forehead": [boxes[0][0] - 8, max(0, min(box[1] for box in boxes) - 120), boxes[-1][2] + 8, min(box[1] for box in boxes) - 4]},
        "body": {"provisional": False},
    }
    view = View(name, size, layers, {}, {}, str(work), True, document)
    squeeze = 1.0 if name == "front" else 0.96
    view = draw_mouths(view, squeeze)
    view = _finish_head(view)
    view = _inset_side_mouths(view)
    view = _polish_mouths(view)
    view = _inset_side_mouths(view)
    corrected = repair.correct_emotions(view)
    if corrected is not None:
        view = corrected
    seated = repair.seat_mouth(view)
    if seated is not None:
        view = seated
    view = _raise_thin_mouths(view)
    view = _grain_mouth_skin(view)
    view = _feather_view(view)
    folder = work / "views" / name
    repair.save_view(view, folder)
    _keep_smile(view, folder)


def _keep_smile(view: View, folder: Path) -> None:
    """``save_view`` writes X and A-H. The smile cell is stored beside them."""
    smile = view.visemes.get("smile")
    if smile is None or not smile.drawn:
        return
    path = folder / "mouths" / "smile.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    smile.image.save(path, format="PNG", optimize=True)
    document = json.loads((folder / "view.json").read_text(encoding="utf-8"))
    document.setdefault("visemes", {})["smile"] = {
        "name": "mouth_smile", "url": "mouths/smile.png",
        "x": smile.x, "y": smile.y, "w": smile.image.width, "h": smile.image.height,
        "z": 10, "parent": "head",
    }
    (folder / "view.json").write_text(json.dumps(document, indent=2), encoding="utf-8")


def _replace_head(view: View, head: np.ndarray) -> View:
    layers = dict(view.layers)
    layers["head"] = _sprite(head)
    return View(view.name, view.size, layers, view.visemes, view.expressions, view.source, view.eyes_track, view.document)


def _finish_head(view: View) -> View:
    """Clear leftover mouth-zone ink and forehead specks on the bare head."""
    head = view.head_canvas.copy()
    found = gates._mouth_zone(view)
    if found is not None:
        zone, (x0, y0, x1, y1) = found
        patch = head[y0:y1, x0:x1]
        lab = gates._lab(patch[..., :3])
        skin = float(np.median(lab[..., 0][zone])) if zone.any() else 0.0
        dark = zone & (lab[..., 0] < 0.68 * skin)
        if dark.any() and skin > 1:
            lifted = lab.copy()
            lifted[..., 0][dark] = np.maximum(lifted[..., 0][dark], 0.70 * skin)
            rgb = cv2.cvtColor(lifted.astype(np.float32), cv2.COLOR_LAB2RGB)
            patch[..., :3][dark] = np.clip(rgb[dark] * 255.0, 0, 255).astype(np.uint8)
            head[y0:y1, x0:x1] = patch
    face = view.face
    if face is not None and face.eyes:
        unit = face.height
        x0 = max(0, int(min(box[0] for box in face.eyes) - 0.15 * unit))
        x1 = min(head.shape[1], int(max(box[2] for box in face.eyes) + 0.15 * unit))
        y0, y1 = max(0, int(face.eye_line - 0.30 * unit)), min(head.shape[0], int(face.eye_line - 0.02 * unit))
        band = np.zeros(head.shape[:2], bool)
        band[y0:y1, x0:x1] = True
        opening = view.layer("eye_socket") or view.layer("eyes")
        eye = opening.mask(view.size) if opening else None
        limit = int(max(4, (0.02 * unit) ** 2))
        head = _fill_specks(head, band, limit=limit, eye=eye)
    return _replace_head(view, head)


def build_pack(plates: Path, out: Path) -> Pack:
    plates, out = Path(plates), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, filename in VIEWS:
        source = plates / filename
        if not source.is_file():
            raise FileNotFoundError(source)
        build_view(name, source, out)
        master = frame_master(cut_plate(source))
        master.save(out / f"master_{name}.png")
    (out / "character.json").write_text(json.dumps({
        "id": "devil",
        "schema": contract.SCHEMA,
        "eyesTrack": True,
        "profileOptional": True,
        "cut": "products.aiwake.animator.factory.create_puppet.remove_background",
        "factory": "products.aiwake.animator.factory.create_puppet.remove_background",
        "mouths": "products.animind_core.mouthset / Aiwake drawn library",
    }, indent=2), encoding="utf-8")
    return load(out)
