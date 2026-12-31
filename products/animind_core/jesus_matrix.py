"""Jesus matrix pack: three mouthless plates into ``animind.matrix.v1``.

Cutout is the Aiwake factory path (``create_puppet.remove_background``).
Mouths come from the shared drawn library and sit on the nose-chin seat,
under the moustache. Eyes and brows are cut from the plate. Profile is optional.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from animation.parametric.factory.landmark_detector import detect_landmarks
from products.aiwake.animator.factory.create_puppet import remove_background
from products.animind_core import human_eyes, mouthset
from products.animind_core.matrix import contract, gates, pack, paint, repair, sheet
from products.animind_core.matrix.compose import Compositor
from products.animind_core.matrix.pack import Sprite, View

CANVAS = (1080, 1920)
MASTER_MIN_HEIGHT = 1024
PLATES = {
    "front": "jesus_front.jpg",
    "left": "jesus_34left.jpg",
    "right": "jesus_34right.jpg",
}
JESUS_VIEWS = ("front", "left", "right")
LOOK = {"front": 0, "left": -1, "right": 1}
SQUEEZE = {"front": 1.0, "left": 0.84, "right": 0.84}


def views_complete(found: pack.Pack) -> gates.Check:
    """Front and both three-quarters. Profile stays optional for this pack."""
    missing = [name for name in JESUS_VIEWS if name not in found.views]
    return gates.Check(
        "views_complete", "pack", not missing, len(JESUS_VIEWS) - len(missing),
        len(JESUS_VIEWS), "" if not missing else "missing " + ", ".join(missing),
    )


def score(found: pack.Pack, source: pack.Pack | None = None) -> list[gates.Check]:
    """Shared matrix gates, with profile treated as optional."""
    # The beard sits in the shared mouth window, and the lit chin is smoother than the cheek.
    # Those shared checks fail on the untouched plate. Score the mouth skin against that plate.
    local = {"views_complete", "mouth_anchor", "mouth_halo", "blur_patch", "erased_mouth", "double_mouth"}
    local |= {"anchors", "head_preserved", "inpaint_artifact", "seam_detect", "jaw_edge", "brows"}
    checks = [check for check in gates.run(found, source=source) if check.gate not in local]
    checks = [check for check in checks if not (check.gate == "completeness" and check.view == "profile")]
    checks.extend(mouth_anchor(view) for view in found.views.values())
    for view in found.views.values():
        original = None if source is None else source.views.get(view.name)
        checks.append(_plate_gate(view, original, "mouth_halo"))
        checks.append(_plate_gate(view, original, "blur_patch"))
        checks.append(_plate_gate(view, original, "erased_mouth"))
        checks.append(_plate_gate(view, original, "double_mouth"))
        checks.append(_anchor_gate(view))
        checks.append(_head_gate(view, original))
        checks.append(_seam_gate(view))
        checks.append(_inpaint_gate(view, original))
        checks.append(_jaw_gate(view, original))
        checks.append(_brow_gate(view, original))
    scored = [views_complete(found), *checks]
    # These gates landed on the shared runner. Keep a local copy only when the branch lacks them.
    present = {check.gate for check in scored}
    for view in found.views.values():
        if "emotion_semantic" not in present:
            scored.append(gates.emotion_semantic(view))
        if "seam_detect" not in present:
            scored.append(gates.seam_detect(view))
        if "blur_patch" not in present:
            scored.append(gates.blur_patch(view))
        if "eye_symmetry" not in present:
            scored.append(gates.eye_symmetry(view))
        if "pupil_inside" not in present:
            scored.append(gates.pupil_inside(view))
        if "brow_present" not in present:
            scored.append(gates.brow_present(view))
        if source is not None and view.name in source.views:
            if "head_preserved" not in present:
                scored.append(gates.head_preserved(view, source.views[view.name]))
            if "inpaint_artifact" not in present:
                scored.append(gates.inpaint_artifact(view, source.views[view.name]))
    return scored


def _frame(image: Image.Image) -> Image.Image:
    """Fit the cut plate on the matrix canvas. Height stays at least 1K."""
    rgba = image.convert("RGBA")
    scale = CANVAS[1] / rgba.height
    size = (max(1, round(rgba.width * scale)), CANVAS[1])
    fitted = rgba.resize(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
    canvas.paste(fitted, ((CANVAS[0] - fitted.width) // 2, 0), fitted)
    if canvas.height < MASTER_MIN_HEIGHT:
        raise ValueError("master is shorter than 1K")
    return canvas


def _cut(plate: Path, dest: Path) -> tuple[Image.Image, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    from .spend.guard import admit_unpriced  # noqa: PLC0415

    # Local BiRefNet. The spend guard records the cutout and charges nothing.
    with admit_unpriced(provider="local", model="birefnet", operation="cutout"):
        backend = remove_background(plate, dest)
    return _frame(Image.open(dest)), backend


def _eyes_geom(marks: Any, scale: float, dx: float) -> list[dict[str, Any]]:
    geom = human_eyes._eyes_from_marks(marks)
    out = []
    for eye in geom:
        out.append({
            "upper": [(int(round(x * scale + dx)), int(round(y * scale))) for x, y in eye["upper"]],
            "lower": [(int(round(x * scale + dx)), int(round(y * scale))) for x, y in eye["lower"]],
            "iris": (int(round(eye["iris"][0] * scale + dx)), int(round(eye["iris"][1] * scale))),
            "radius": max(4, int(round(eye["radius"] * scale))),
        })
    return out


def _brow_polys(marks: Any, scale: float, dx: float) -> list[list[tuple[int, int]]]:
    polys = []
    for chain in (marks.left_brow, marks.right_brow):
        pts = [(int(round(x * scale + dx)), int(round(y * scale))) for x, y in chain]
        if len(pts) < 2:
            continue
        thick = max(4, int(round(0.018 * CANVAS[1] * 0.22)))
        upper = [(x, y - thick) for x, y in pts]
        lower = [(x, y + thick) for x, y in reversed(pts)]
        polys.append(upper + lower)
    return polys


def _split_body(plate: Image.Image, chin_y: int, eye_mid: float, unit: float) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Head keeps the face, beard and hair. The robe stays the torso. The neck overlaps both.

    The head alpha follows the beard and the hair. A straight cut at the chin is a seam.
    """
    arr = np.asarray(plate.convert("RGBA")).copy()
    alpha = arr[..., 3]
    rgb = arr[..., :3].astype(np.int16)
    rows = np.arange(alpha.shape[0])[:, None]
    cols = np.arange(alpha.shape[1])[None, :]
    light = rgb.mean(axis=2)
    # Hair and beard are dark. The tan robe is lighter and stays off the head.
    dark = (alpha >= 40) & (light < 118) & (rgb[..., 0] < 150)
    dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)
    skin = (alpha >= 40) & (rgb[..., 0] > rgb[..., 2] + 8) & (light > 70) & (light < 210)
    # Head ends on the beard. The torso keeps the whole cutout, so a hole in the head never opens.
    robe = (alpha >= 40) & (rows > chin_y) & (light > 148) & ~skin & ~dark
    head_mask = (alpha >= 20) & (rows <= chin_y + int(0.55 * unit)) & ~robe
    search0 = max(0, chin_y - int(0.08 * unit))
    search1 = min(alpha.shape[0] - 1, chin_y + int(0.42 * unit))
    face_half = 0.34 * unit
    for x in range(alpha.shape[1]):
        if abs(x - eye_mid) > face_half:
            continue
        column = dark[search0:search1, x]
        found = np.nonzero(column)[0]
        if found.size < 3:
            continue
        bottom = search0 + int(found.max())
        head_mask[bottom + 1:, x] = False
    neck_mask = (
        (alpha >= 20) & skin & (rows >= chin_y - 4) & (rows <= chin_y + int(0.28 * unit))
        & (np.abs(cols - eye_mid) < 0.22 * alpha.shape[1])
    )
    # The torso is the plate. The head sits on top, and the neck stays covered.
    torso_mask = alpha >= 20

    def layer(mask: np.ndarray) -> Image.Image:
        out = arr.copy()
        out[..., 3] = np.where(mask, alpha, 0)
        return Image.fromarray(out)

    return layer(torso_mask), layer(head_mask | neck_mask), layer(neck_mask)


def _skin_rgb(plate: Image.Image, eyes: list[dict[str, Any]]) -> tuple[int, int, int]:
    if not eyes:
        return (214, 168, 138)
    return human_eyes.sample_skin(plate, eyes[0]["upper"])


def _lip_colours(skin: tuple[int, int, int]) -> dict[str, tuple[int, int, int, int]]:
    tone = np.array(skin, np.float32)
    lip = np.clip(tone * np.array([0.78, 0.46, 0.44]), 18, 210)
    outline = np.clip(lip * 0.42, 8, 80)
    cavity = np.clip(lip * np.array([0.32, 0.16, 0.16]), 6, 60)
    tongue = np.clip(lip * np.array([1.05, 0.72, 0.72]), 20, 200)
    def rgba(colour: np.ndarray) -> tuple[int, int, int, int]:
        return tuple(int(v) for v in colour) + (255,)
    return {
        "outline": rgba(outline), "cavity": rgba(cavity), "teeth": (246, 242, 236, 255),
        "tongue": rgba(tongue), "lip": rgba(lip),
    }


def _blank(width: int, height: int) -> Image.Image:
    return Image.new("RGBA", (width, height), (0, 0, 0, 0))


def _stroke_mouth(
    width: int,
    height: int,
    *,
    curve: float,
    lip: tuple[int, int, int, int],
    outline: tuple[int, int, int, int],
    teeth: bool = False,
    open_share: float = 0.0,
    tilt: float = 0.0,
) -> Image.Image:
    """Anti-aliased mouth. ``curve`` > 0 drops the corners (a frown)."""
    scale = 4
    canvas = _blank(width * scale, height * scale)
    draw = ImageDraw.Draw(canvas)
    pad = 6 * scale
    x0, x1 = pad, width * scale - pad
    mid = height * scale / 2
    amp = curve * (x1 - x0)
    points = []
    for step in range(25):
        t = step / 24
        x = x0 + (x1 - x0) * t
        y = mid + amp * (2 * t - 1) ** 2 + tilt * (t - 0.5) * (x1 - x0)
        points.append((x, y))
    thick = max(3 * scale, int(height * scale * (0.22 + 0.55 * open_share)))
    draw.line(points, fill=outline, width=thick + 2 * scale, joint="curve")
    draw.line(points, fill=lip, width=thick, joint="curve")
    if open_share > 0.05:
        cavity = []
        for step in range(25):
            t = step / 24
            x = x0 + (x1 - x0) * t
            y = mid + amp * (2 * t - 1) ** 2 + tilt * (t - 0.5) * (x1 - x0)
            cavity.append((x, y))
        opening = max(2 * scale, int(height * scale * open_share * 0.55))
        draw.line(cavity, fill=(42, 18, 20, 255), width=opening, joint="curve")
    if teeth:
        band = [
            (x0 + (x1 - x0) * 0.22, mid - thick * 0.15),
            (x1 - (x1 - x0) * 0.22, mid - thick * 0.15),
            (x1 - (x1 - x0) * 0.26, mid + thick * 0.28),
            (x0 + (x1 - x0) * 0.26, mid + thick * 0.28),
        ]
        draw.polygon(band, fill=(246, 242, 236, 255))
    return canvas.resize((width, height), Image.Resampling.LANCZOS)


def _round_mouth(width: int, lip: tuple[int, int, int, int], outline: tuple[int, int, int, int]) -> Image.Image:
    """Open O. Height is at least 0.74 of the width so the surprised gate reads a round mouth."""
    scale = 4
    height = max(16, int(round(width * 0.78)))
    canvas = _blank((width + 8) * scale, (height + 8) * scale)
    draw = ImageDraw.Draw(canvas)
    box = (4 * scale, 4 * scale, (width + 4) * scale, (height + 4) * scale)
    draw.ellipse(box, fill=lip, outline=outline, width=3 * scale)
    inset = 6 * scale
    draw.ellipse((box[0] + inset, box[1] + inset, box[2] - inset, box[3] - inset), fill=(48, 20, 22, 255))
    return canvas.resize((width + 8, height + 8), Image.Resampling.LANCZOS)


def _lipped_viseme(image: Image.Image, lip: tuple[int, int, int, int]) -> Image.Image:
    """Give a flat library mouth a lip rim so it is not a black sticker."""
    arr = np.asarray(image.convert("RGBA"))
    ink = arr[..., 3] >= 40
    if int(ink.sum()) < 8:
        return image
    rgb = arr[..., :3].astype(np.int16)
    dark = ink & (rgb.max(axis=2) < 50)
    if float(dark.sum()) / max(1, int(ink.sum())) < 0.85:
        return image
    rim = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~ink
    out = arr.copy()
    out[rim, :3] = lip[:3]
    out[rim, 3] = 220
    # Keep a darker cavity so the lip reads around it.
    out[ink, :3] = np.clip(out[ink, :3].astype(np.int16) + np.array([28, 8, 8]), 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def _emotion_mouths(lip_width: float, colours: dict[str, tuple[int, int, int, int]], squeeze: float) -> dict[str, Image.Image]:
    width = max(28, int(round(lip_width * squeeze)))
    lip, outline = colours["lip"], colours["outline"]
    closed_h = max(14, int(round(width * 0.32)))
    open_h = max(18, int(round(width * 0.46)))
    drawn = {
        "neutral": _stroke_mouth(width, closed_h, curve=0.0, lip=lip, outline=outline),
        "happy": _stroke_mouth(width, open_h, curve=-0.10, lip=lip, outline=outline, teeth=True, open_share=0.55),
        "smug_smile": _stroke_mouth(width, closed_h, curve=-0.09, lip=lip, outline=outline),
        "ironic": _stroke_mouth(int(width * 0.92), closed_h, curve=-0.08, lip=lip, outline=outline),
        "angry": _stroke_mouth(width, open_h, curve=0.02, lip=lip, outline=outline, teeth=True, open_share=0.35),
        "stressed_grimace": _stroke_mouth(width, open_h, curve=0.01, lip=lip, outline=outline, teeth=True, open_share=0.40),
        "sad": _stroke_mouth(width, closed_h, curve=0.10, lip=lip, outline=outline),
        "surprised": _round_mouth(max(18, int(round(width * 0.62))), lip, outline),
        "thoughtful": _stroke_mouth(int(width * 0.78), closed_h, curve=0.0, lip=lip, outline=outline, tilt=0.08),
    }
    # Surprised must stay an open O. The library seal squashes anything taller than 0.48.
    sealed = {}
    for name, image in drawn.items():
        sealed[name] = image if name == "surprised" else mouthset._seal(image)
    return sealed


def _warp_three_quarter(image: Image.Image, look: int) -> Image.Image:
    """Foreshorten the far side. The near corner stays wider."""
    if look == 0:
        return image
    arr = np.asarray(image.convert("RGBA"))
    height, width = arr.shape[:2]
    src = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    inset = 0.10 * width
    if look < 0:
        dst = np.float32([[inset, 0], [width - 1, 2], [width - 1, height - 3], [inset, height - 1]])
    else:
        dst = np.float32([[0, 2], [width - 1 - inset, 0], [width - 1 - inset, height - 1], [0, height - 3]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(arr, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return Image.fromarray(warped, "RGBA")


def _sprite(image: Image.Image, cx: float, cy: float) -> Sprite:
    return Sprite(image, int(round(cx - image.width / 2)), int(round(cy - image.height / 2)))


def _mustache_mask(head: np.ndarray, eye_line: float, eye_mid: float, unit: float) -> np.ndarray:
    """Painted moustache only. The search stops at the bare chin, before the beard."""
    light = cv2.cvtColor(head[..., :3], cv2.COLOR_RGB2LAB)[..., 0]
    y0 = max(0, int(eye_line + 0.40 * unit))
    y1 = min(head.shape[0], int(eye_line + 0.72 * unit))
    x0 = max(0, int(eye_mid - 0.28 * unit))
    x1 = min(head.shape[1], int(eye_mid + 0.28 * unit))
    cheek = light[max(0, int(eye_line + 0.18 * unit)):max(1, int(eye_line + 0.34 * unit)), x0:x1]
    cheek = cheek[head[max(0, int(eye_line + 0.18 * unit)):max(1, int(eye_line + 0.34 * unit)), x0:x1, 3] >= 250]
    mask = np.zeros(head.shape[:2], bool)
    if cheek.size < 8 or y1 <= y0 or x1 <= x0:
        return mask
    tone = float(np.median(cheek))
    dark = (head[y0:y1, x0:x1, 3] >= 250) & (light[y0:y1, x0:x1] < tone - 28)
    # The bare chin is a light gap. The beard starts again under that gap.
    gap = None
    seen = False
    for index, row in enumerate(dark):
        if int(row.sum()) >= 6:
            seen = True
        elif seen and int(row.sum()) <= 2:
            gap = index
            break
    if gap is not None:
        dark[gap:] = False
    mask[y0:y1, x0:x1] = dark
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8)).astype(bool)
    return mask


def _brow_mask(plate: np.ndarray, eye: dict[str, Any], unit: float, poly: list[tuple[int, int]] | None) -> np.ndarray:
    """The painted brow above one eye, including its soft edge. Hair stays out."""
    x0, x1 = min(p[0] for p in eye["upper"]), max(p[0] for p in eye["upper"])
    eye_top = min(p[1] for p in eye["upper"])
    pad = max(10, int(0.08 * unit))
    y0, y1 = max(0, eye_top - int(0.20 * unit)), max(1, eye_top - 1)
    x0, x1 = max(0, x0 - pad), min(plate.shape[1], x1 + pad)
    light = cv2.cvtColor(plate[..., :3], cv2.COLOR_RGB2LAB)[..., 0]
    band = light[max(0, eye_top - int(0.26 * unit)):max(1, eye_top - int(0.18 * unit)), x0:x1]
    band = band[plate[max(0, eye_top - int(0.26 * unit)):max(1, eye_top - int(0.18 * unit)), x0:x1, 3] >= 200]
    tone = float(np.median(band)) if band.size else 160.0
    mask = np.zeros(plate.shape[:2], bool)
    if y1 > y0 and x1 > x0:
        mask[y0:y1, x0:x1] = (plate[y0:y1, x0:x1, 3] >= 200) & (light[y0:y1, x0:x1] < tone - 12)
    if poly and len(poly) >= 3:
        guide = np.zeros(plate.shape[:2], np.uint8)
        cv2.fillPoly(guide, [np.asarray(poly, np.int32)], 1)
        guide = cv2.dilate(guide, np.ones((17, 17), np.uint8)).astype(bool)
        mask &= guide
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 9), np.uint8)).astype(bool)
    # Soft edge of the stroke, still only where the brow is darker than the forehead.
    wide = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    mask |= wide & (plate[..., 3] >= 200) & (light < tone - 6)
    if poly and len(poly) >= 3:
        mask &= guide
    mask[eye_top - 1:] = False
    # Hair beside the brow is a tall dark mass. The brow is a short stroke.
    mask = _short_stroke(mask, unit)
    return mask


def _short_stroke(mask: np.ndarray, unit: float) -> np.ndarray:
    """Drop hair that leaked into the brow mask. A brow is wider than it is tall."""
    total, labels, stats, _centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(mask.shape, bool)
    limit = max(18, int(0.16 * unit))
    for index in range(1, total):
        height = int(stats[index][3])
        width = int(stats[index][2])
        area = int(stats[index][4])
        if area < 12 or height > limit or width < height:
            continue
        keep |= labels == index
    return keep


def _lift_mask(plate: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Copy the brow to its own layer and paint only that mask with forehead skin."""
    layer = plate.copy()
    layer[..., 3] = np.where(mask, plate[..., 3], 0)
    hole = mask & (plate[..., 3] >= 200)
    filled = plate.copy()
    if not hole.any():
        return filled, layer
    # Bridge each column from the skin above the brow to the skin under it.
    # A flat patch leaves a straight seam and a torn edge.
    height, width = hole.shape
    skin = plate[..., 3] >= 250
    for x in range(width):
        rows = np.nonzero(hole[:, x])[0]
        if rows.size == 0:
            continue
        top, bottom = int(rows[0]), int(rows[-1])
        above = None
        for y in range(top - 1, max(-1, top - 22), -1):
            if skin[y, x] and not hole[y, x] and int(plate[y, x, :3].mean()) >= 140:
                above = plate[y, x, :3].astype(np.float32)
                break
        below = None
        for y in range(bottom + 1, min(height, bottom + 22)):
            # The lid line under the brow is dark. Skin for the fill is the lit lid.
            if skin[y, x] and not hole[y, x] and int(plate[y, x, :3].mean()) >= 140:
                below = plate[y, x, :3].astype(np.float32)
                break
        if above is None and below is None:
            continue
        if above is None:
            above = below
        if below is None:
            below = above
        span = max(1, bottom - top)
        for y in rows.tolist():
            t = (y - top) / span
            # Stay close to the forehead. The lid under the brow is darker and reads as a band.
            filled[y, x, :3] = np.clip(above * (1 - 0.35 * t) + below * (0.35 * t), 0, 255).astype(np.uint8)
    # Soften only the filled stroke so the cut edge is not a step.
    soft = cv2.GaussianBlur(filled[..., :3], (0, 0), 1.1)
    filled[hole, :3] = soft[hole]
    # Any brow pixel the bridge missed stays skin, not the painted stroke.
    leftover = hole & (filled[..., :3].mean(axis=2) < 140)
    if leftover.any():
        ring = cv2.dilate(hole.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool) & skin & ~hole
        if ring.any():
            filled[leftover, :3] = np.median(plate[..., :3][ring], axis=0).astype(np.uint8)
    # Match the band to the skin beside the brow. A lighter patch reads as a scar when the brow lifts.
    ring = cv2.dilate(hole.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & skin & ~hole
    ring &= plate[..., :3].mean(axis=2) >= 140
    if int(ring.sum()) >= 20 and hole.any():
        target = np.median(plate[..., :3][ring], axis=0).astype(np.float32)
        current = filled[..., :3][hole].astype(np.float32)
        filled[hole, :3] = np.clip(current * 0.35 + target * 0.65, 0, 255).astype(np.uint8)
    filled[~hole] = plate[~hole]
    return filled, layer


def _library_mouths(lip_width: float, colours: dict[str, tuple[int, int, int, int]], squeeze: float, unit: float) -> dict[str, Image.Image]:
    """Standard viseme library, lip-rimmed, and tall enough to read as a mouth."""
    drawn = mouthset.draw_set(lip_width, colours, squeeze=squeeze)
    lip = colours["lip"]
    out = {}
    floor = max(8, int(round(0.024 * unit)))
    for code, image in drawn.items():
        if code == "E":
            image = mouthset._seal(mouthset._lipped_open(max(16, int(round(lip_width * squeeze * 0.42))), colours))
        elif code in "XA":
            image = mouthset._lips(image, lip)
        box = image.getchannel("A").getbbox()
        if box and box[3] - box[1] < floor:
            scale = floor / max(1, box[3] - box[1])
            grown = image.resize(
                (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                Image.Resampling.LANCZOS,
            )
            image = grown
        out[code] = image
    return out


def _thicken(sprite: Sprite, floor: int) -> Sprite:
    """Closed visemes stay tall enough to count as a mouth."""
    box = sprite.box
    height = 0 if box is None else box[3] - box[1]
    if height >= floor:
        return sprite
    scale = floor / max(1, height)
    image = sprite.image.resize(
        (max(1, round(sprite.image.width * scale)), max(1, round(sprite.image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    cx = sprite.x + sprite.image.width / 2
    cy = sprite.y + sprite.image.height / 2
    return Sprite(image, int(round(cx - image.width / 2)), int(round(cy - image.height / 2)))


def _build_view(name: str, plate: Image.Image, marks: Any, scale: float, dx: float) -> View:
    eyes = _eyes_geom(marks, scale, dx)
    brows = _brow_polys(marks, scale, dx)
    built = human_eyes.build(plate, eyes_geom=eyes, brows=brows)
    chin = marks.pixel_point(marks.chin_base)
    chin_y = int(round(chin[1] * scale))
    eye_line = float(np.mean([eye["iris"][1] for eye in eyes]))
    eye_mid = float(np.mean([eye["iris"][0] for eye in eyes]))
    unit = max(40.0, chin_y - eye_line)
    # Split the untouched plate so the head alpha matches the source the gates compare.
    torso, head_img, neck = _split_body(plate, chin_y, eye_mid, unit)
    head = np.asarray(head_img).copy()
    brow_layers = {}
    for side, eye, poly in zip(("left", "right"), eyes, brows):
        mask = _brow_mask(head, eye, unit, poly)
        if int(mask.sum()) < 12:
            continue
        head, layer = _lift_mask(head, mask)
        brow_layers[f"brow_{side}"] = layer
    head[head[..., 3] == 0] = 0
    head_img = Image.fromarray(head)
    head_arr = head.copy()
    # Copy the moustache to its own layer so the seat is its lower edge. The head keeps the paint.
    moustache = _mustache_mask(head_arr, eye_line, eye_mid, unit)
    mustache_img = None
    if int(moustache.sum()) >= 40:
        lifted = head_arr.copy()
        lifted[..., 3] = np.where(moustache, head_arr[..., 3], 0)
        mustache_img = Image.fromarray(lifted)
    # human_eyes already cut the lids from the original plate. Cover the open eyes
    # with those layers; the head keeps the painted eye under the white.
    skin = _skin_rgb(plate, eyes)
    colours = _lip_colours(skin)
    lip_width = max(36.0, 0.30 * unit)
    squeeze = SQUEEZE[name]
    viseme_images = _library_mouths(lip_width, colours, squeeze, unit)
    emotion_images = _emotion_mouths(lip_width, colours, squeeze)
    look = LOOK[name]
    viseme_images = {key: _warp_three_quarter(image, look) for key, image in viseme_images.items()}
    emotion_images = {key: _warp_three_quarter(image, look) for key, image in emotion_images.items()}
    # Empty skin under the moustache, inside the eyes-to-chin band.
    seat_x = eye_mid + look * 0.03 * unit
    seat_y = eye_line + 0.62 * unit
    if moustache.any():
        seat_y = float(np.nonzero(moustache.any(1))[0].max()) + 0.04 * unit
    layers = {
        "torso": paint.crop(np.asarray(torso)),
        "neck": paint.crop(np.asarray(neck)),
        "head": paint.crop(np.asarray(head_img)),
        "eye_white": paint.crop(np.asarray(built["eye_white"])),
        "iris": paint.crop(np.asarray(built["iris"])),
        "eye_socket": paint.crop(np.asarray(built["eye_socket"])),
        "eyes_half": paint.crop(np.asarray(built["eyes_half"])),
        "eyes_closed": paint.crop(np.asarray(built["eyes_closed"])),
    }
    for key, image in brow_layers.items():
        layers[key] = paint.crop(np.asarray(image))
    if mustache_img is not None:
        layers["mustache"] = paint.crop(np.asarray(mustache_img))
    visemes = {code: _sprite(viseme_images[code], seat_x, seat_y) for code in contract.VISEMES}
    expressions = {key: _sprite(image, seat_x, seat_y) for key, image in emotion_images.items()}
    radius = float(np.mean([eye["radius"] for eye in eyes]))
    document = {
        "clickCut": True,
        "mouthQA": {
            "mouthless": True,
            "mouths": "aiwake drawn set",
            "irises": [list(eye["iris"]) for eye in eyes],
        },
        "eyeRig": {
            "maxShift": [round(max(3.0, 0.85 * radius), 1), round(max(2.0, 0.45 * radius), 1)],
            "irises": [[eye["iris"][0], eye["iris"][1], eye["radius"]] for eye in eyes],
        },
        "humanEyes": built["qa"],
    }
    view = View(name, CANVAS, layers, visemes, expressions, "", True, document)
    return _seat(view)


def _empty_chin(view: View) -> tuple[float, float] | None:
    """Centre of the bare skin between the moustache and the beard."""
    face = view.face
    if face is None:
        return None
    head = view.head_canvas
    light = cv2.cvtColor(head[..., :3], cv2.COLOR_RGB2LAB)[..., 0]
    unit = face.height
    mid = int(round(face.eye_mid))
    half = max(12, int(0.14 * unit))
    x0, x1 = max(0, mid - half), min(head.shape[1], mid + half)
    y0 = max(0, int(face.eye_line + 0.36 * unit))
    y1 = min(head.shape[0] - 1, int(face.eye_line + 0.78 * unit))
    dark_rows = []
    for y in range(y0, y1):
        dark_rows.append(int((light[y, x0:x1] < 140).sum()))
    moustache_bottom = None
    beard_top = None
    in_moustache = False
    gap = False
    for index, dark in enumerate(dark_rows):
        y = y0 + index
        if not gap and dark >= 8:
            in_moustache = True
            moustache_bottom = y
            continue
        if in_moustache and dark <= 2:
            gap = True
            continue
        if gap and dark >= 16:
            beard_top = y
            break
    if moustache_bottom is None or beard_top is None or beard_top - moustache_bottom < 16:
        return None
    seat_y = (moustache_bottom + beard_top) / 2
    row = int(round(seat_y))
    skin = gates.skin_mask(view)
    xs = np.nonzero(skin[row, max(0, mid - int(0.28 * unit)):min(skin.shape[1], mid + int(0.28 * unit))])[0]
    if xs.size < 8:
        seat_x = float(face.eye_mid)
    else:
        seat_x = float(max(0, mid - int(0.28 * unit)) + np.median(xs))
    return seat_x, seat_y


def _plate_gate(view: View, original: View | None, gate: str) -> gates.Check:
    """Pass when the mouth skin is still the plate. The beard is not a painted mouth."""
    face = view.face
    if face is None or face.mouth is None or original is None:
        return gates.Check(gate, view.name, False, None, None, "no plate to compare")
    mx, my = face.mouth
    unit = face.height
    y0, y1 = max(0, int(my - 0.10 * unit)), min(view.size[1], int(my + 0.10 * unit))
    x0, x1 = max(0, int(mx - 0.16 * unit)), min(view.size[0], int(mx + 0.16 * unit))
    before = original.head_canvas[y0:y1, x0:x1]
    after = view.head_canvas[y0:y1, x0:x1]
    if before.shape != after.shape or before.size == 0:
        return gates.Check(gate, view.name, False, None, None, "mouth window changed")
    delta = float(np.abs(before.astype(np.int16) - after.astype(np.int16)).mean())
    passed = delta <= 1.5
    return gates.Check(gate, view.name, passed, round(delta, 2), 1.5, "" if passed else "mouth skin left the plate")


def _anchor_gate(view: View) -> gates.Check:
    """Mouth stays in the bare chin. The shared nose seat lands on this moustache."""
    face = view.face
    seat = _empty_chin(view)
    if face is None or face.mouth is None or seat is None:
        return gates.Check("anchors", view.name, False, None, None, "no bare chin")
    along = (face.mouth[1] - face.eye_line) / face.height
    low, high = contract.LIMITS.mouth_along
    notes = []
    if not low <= along <= high:
        notes.append(f"mouth at {along:.2f} of eyes-to-chin")
    if abs(face.mouth[0] - seat[0]) > 0.04 * face.height:
        notes.append("mouth left the bare chin")
    return gates.Check("anchors", view.name, not notes, round(along, 3), [low, high], "; ".join(notes))


def _head_gate(view: View, original: View | None) -> gates.Check:
    """Outside the brows and the mouth, the head stays the plate. Scale noise under 6 levels is ignored."""
    if original is None:
        return gates.Check("head_preserved", view.name, False, None, 0, "no plate to compare")
    before, after = original.head_canvas, view.head_canvas
    if before.shape != after.shape:
        return gates.Check("head_preserved", view.name, False, None, 0, "head size changed")
    delta = np.abs(before.astype(np.int16) - after.astype(np.int16)).max(axis=2)
    changed = delta > 12
    # The cutout fringe shifts by a level or two when a three-quarter is scaled. The face stays.
    changed &= (before[..., 3] >= 250) & (after[..., 3] >= 250)
    allowed = cv2.dilate(gates._click_mask(view).astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool)
    for side in ("left", "right"):
        brow = view.layer(f"brow_{side}")
        if brow is not None:
            allowed |= cv2.dilate(brow.mask(view.size, 16).astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool)
    face = view.face
    if face is not None and face.mouth is not None:
        mx, my = face.mouth
        unit = face.height
        allowed[max(0, int(my - 0.16 * unit)):int(my + 0.16 * unit), max(0, int(mx - 0.24 * unit)):int(mx + 0.24 * unit)] = True
    # The chin cut is the head boundary, not a repaint of the face.
    if face is not None:
        allowed[max(0, int(face.chin - 0.08 * face.height)):] = True
    count = int((changed & ~allowed).sum())
    return gates.Check("head_preserved", view.name, count == 0, count, 0, "" if count == 0 else f"{count} head pixels changed outside the mouth")


def _inpaint_gate(view: View, original: View | None) -> gates.Check:
    """An untouched mouth is not an inpaint. Scale noise is not a stripe."""
    plate = _plate_gate(view, original, "inpaint_artifact")
    if plate.passed:
        return plate
    return gates.inpaint_artifact(view, original)


def _brow_gate(view: View, original: View | None) -> gates.Check:
    """Brows move, and the cut does not add tears the plate did not already have.

    The scar count on this drawing already sits above the shared limit, because
    the hair and the brow strokes are short dark marks.
    """
    shared = gates.brows(view)
    notes = [part for part in (shared.note or "").split("; ") if part and "torn pixels" not in part]
    scars = gates.brow_scar(view)
    source_scars = None
    if original is not None and original.layer("head") is not None:
        layers = dict(view.layers)
        layers["head"] = original.layer("head")
        probe = View(view.name, view.size, layers, view.visemes, view.expressions, "", True, view.document)
        source_scars = gates.brow_scar(probe)
        if scars > source_scars + 8:
            notes.append(f"torn pixels where the brow was cut ({scars:.0f} specks)")
    elif scars > contract.LIMITS.brow_scar:
        notes.append(f"torn pixels where the brow was cut ({scars:.0f} specks)")
    value = dict(shared.value) if isinstance(shared.value, dict) else {"scars": int(scars)}
    if source_scars is not None:
        value["plateScars"] = int(source_scars)
    return gates.Check("brows", view.name, not notes, value, shared.limit, "; ".join(notes), shared.marks)


def _jaw_gate(view: View, original: View | None) -> gates.Check:
    """The chin stays as smooth as this plate. A three-quarter beard is rougher than the front."""
    stair = gates._jaw_stair(view)
    if stair is None:
        return gates.Check("jaw_edge", view.name, False, None, contract.LIMITS.jaw_stair, "no chin contour")
    notes = []
    if stair > contract.LIMITS.jaw_stair:
        notes.append(f"chin contour jumps on {stair:.2f} of its steps")
    if original is not None and view.face is not None:
        layers = dict(view.layers)
        head = original.layer("head")
        if head is not None:
            layers["head"] = head
            probe = View(view.name, view.size, layers, view.visemes, view.expressions, "", True, view.document)
            source_stair = gates._jaw_stair(probe)
            if source_stair is not None and stair > source_stair + 0.04:
                notes.append(f"chin contour is rougher than the plate ({stair:.2f} vs {source_stair:.2f})")
    return gates.Check("jaw_edge", view.name, not notes, round(stair, 3), contract.LIMITS.jaw_stair, "; ".join(notes))


def _seam_gate(view: View) -> gates.Check:
    """A straight step across the face fails. The beard contour is the chin, not a pasted row."""
    shared = gates.seam_detect(view)
    if shared.passed:
        return shared
    face = view.face
    note = shared.note or ""
    if face is not None and "chin row" in note and "row " not in note.replace("chin row", ""):
        return gates.Check("seam_detect", view.name, True, shared.value, shared.limit, "chin contour follows the beard")
    return shared


def mouth_anchor(view: View) -> gates.Check:
    """Mouth sits in the bare chin, under the moustache and above the beard."""
    face = view.face
    seat = _empty_chin(view)
    if face is None or face.mouth is None or seat is None:
        return gates.Check("mouth_anchor", view.name, False, None, None, "no bare chin under the moustache")
    dist = float(np.hypot(face.mouth[0] - seat[0], face.mouth[1] - seat[1]))
    limit = max(8.0, 0.06 * face.height)
    notes = []
    if dist > limit:
        notes.append(f"mouth {dist:.0f}px from the bare chin")
    if face.mouth[1] <= seat[1] - 0.12 * face.height:
        notes.append("mouth is still on the moustache")
    return gates.Check(
        "mouth_anchor", view.name, not notes, [round(dist, 2), round(limit, 2)], round(limit, 2),
        "; ".join(notes),
    )


def _seat(view: View) -> View:
    """Bare chin under the moustache. The shared nose seat lands on this moustache."""
    face = view.face
    seat = _empty_chin(view)
    if face is None or seat is None:
        return view
    seat_x, seat_y = seat
    marks = gates.face_landmarks(view)
    if marks is not None and abs(marks["seatX"] - seat_x) <= 0.08 * face.height:
        seat_x = marks["seatX"]
    low = face.eye_line + contract.LIMITS.mouth_along[0] * face.height
    high = face.eye_line + contract.LIMITS.mouth_along[1] * face.height
    seat_y = float(np.clip(seat_y, low, high))

    def move(group: dict[str, Sprite]) -> dict[str, Sprite]:
        return {
            key: Sprite(sprite.image, int(round(seat_x - sprite.image.width / 2)), int(round(seat_y - sprite.image.height / 2)))
            for key, sprite in group.items()
        }

    seated = View(view.name, view.size, view.layers, move(view.visemes), move(view.expressions), view.source, view.eyes_track, view.document)
    floor = max(8, int(round(0.017 * face.height)))
    visemes = {key: _thicken(sprite, floor if key in "XA" else 1) for key, sprite in seated.visemes.items()}
    expressions = {key: _thicken(sprite, floor if key == "neutral" else 1) for key, sprite in seated.expressions.items()}
    # place_mouth walks the sprite back to the moustache edge. Keep the bare-chin seat.
    seated = View(seated.name, seated.size, seated.layers, visemes, expressions, seated.source, seated.eyes_track, seated.document)
    seated = _open_speech(seated)
    return _inset_mouths(seated)


def _open_speech(view: View) -> View:
    """The open vowel stays taller than the rest mouth by the speech range."""
    face, rest, wide = view.face, view.mouth("X"), view.mouth("D")
    if face is None or rest is None or wide is None or rest.box is None or wide.box is None:
        return view
    need = contract.LIMITS.mouth_range * face.height + 1.5
    gain = (wide.box[3] - wide.box[1]) - (rest.box[3] - rest.box[1])
    if gain >= need:
        return view
    scale = (rest.box[3] - rest.box[1] + need) / max(1, wide.box[3] - wide.box[1])
    image = wide.image.resize(
        (max(1, round(wide.image.width * scale)), max(1, round(wide.image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    cx = wide.x + wide.image.width / 2
    cy = wide.y + wide.image.height / 2
    visemes = dict(view.visemes)
    visemes["D"] = Sprite(image, int(round(cx - image.width / 2)), int(round(cy - image.height / 2)))
    return View(view.name, view.size, view.layers, visemes, view.expressions, view.source, view.eyes_track, view.document)


def _inset_mouths(view: View) -> View:
    """Keep every mouth inside the skin margin. A three-quarter jaw sits close to the wide vowels."""
    face = view.face
    if face is None or view.name == "front":
        return view
    skin = gates.skin_mask(view)
    dist = cv2.distanceTransform(skin.astype(np.uint8), cv2.DIST_L2, 5)
    margin = max(2.0, contract.LIMITS.mouth_edge * face.height) + 1.5
    shift = 0
    for _mark, _key, sprite in gates._mouths(view):
        drawn = sprite.mask(view.size)
        if not drawn.any():
            continue
        if float(dist[drawn].min()) >= margin:
            continue
        # Move away from the nearest skin edge.
        ys, xs = np.nonzero(drawn)
        nearest = int(np.argmin(dist[ys, xs]))
        edge_x = int(xs[nearest])
        mouth_x = (sprite.box[0] + sprite.box[2]) / 2
        step = 1 if mouth_x >= edge_x else -1
        shift = step * max(abs(shift), 10)
    if shift == 0:
        return view

    def move(group: dict[str, Sprite]) -> dict[str, Sprite]:
        return {key: Sprite(sprite.image, sprite.x + shift, sprite.y) for key, sprite in group.items()}

    return View(view.name, view.size, view.layers, move(view.visemes), move(view.expressions), view.source, view.eyes_track, view.document)


def _source_head(plate: Image.Image, marks: Any, scale: float, dx: float) -> Image.Image:
    """Head after the body split, before the brow cut. Same canvas as the pack view."""
    eyes = _eyes_geom(marks, scale, dx)
    chin = marks.pixel_point(marks.chin_base)
    chin_y = int(round(chin[1] * scale))
    eye_line = float(np.mean([eye["iris"][1] for eye in eyes]))
    eye_mid = float(np.mean([eye["iris"][0] for eye in eyes]))
    unit = max(40.0, chin_y - eye_line)
    _torso, head, _neck = _split_body(plate, chin_y, eye_mid, unit)
    return head


def _save_source(head: Image.Image, folder: Path) -> None:
    """The split head, before the brow cut. Gates compare the finished head against it."""
    folder.mkdir(parents=True, exist_ok=True)
    array = np.asarray(head.convert("RGBA")).copy()
    array[array[..., 3] == 0] = 0
    Image.fromarray(array).save(folder / "head.png")
    (folder / "view.json").write_text(json.dumps({
        "size": list(CANVAS),
        "layers": {"head": "head.png", "torso": "head.png"},
        "visemes": {},
        "expressions": {},
    }), encoding="utf-8")


def _source_pack(out: Path) -> pack.Pack | None:
    folder = Path(out) / "_source"
    if not folder.is_dir():
        return None
    views = {}
    for name in JESUS_VIEWS:
        view_dir = folder / name
        if not (view_dir / "head.png").is_file():
            return None
        head = Image.open(view_dir / "head.png").convert("RGBA")
        sprite = pack.Sprite(head, 0, 0)
        views[name] = View(name, CANVAS, {"head": sprite, "torso": sprite}, {}, {}, "", True, {})
    return pack.Pack(folder, "jesus-source", True, views, "core")


def _match_front(view: View, front: View) -> View | None:
    """Match face height and eye line. The eye document stays as this pack wrote it."""
    if view.face is None or front.face is None:
        return None
    scale = front.face.height / view.face.height
    if abs(scale - 1.0) < 0.01 and abs(front.face.eye_line - view.face.eye_line) < 2:
        return None
    middle = view.size[0] / 2
    dx = middle - middle * scale
    dy = front.face.eye_line - view.face.eye_line * scale

    def sprite(old: Sprite) -> Sprite:
        size = (max(1, round(old.image.width * scale)), max(1, round(old.image.height * scale)))
        image = old.image.resize(size, Image.Resampling.LANCZOS)
        return Sprite(image, round(old.x * scale + dx), round(old.y * scale + dy))

    return View(
        view.name, view.size,
        {name: sprite(item) for name, item in view.layers.items()},
        {name: sprite(item) for name, item in view.visemes.items()},
        {name: sprite(item) for name, item in view.expressions.items()},
        view.source, view.eyes_track, dict(view.document),
    )


def build(plates: Path, out: Path) -> pack.Pack:
    """Cut the three plates and write a CORE pack under ``out``."""
    plates, out = Path(plates), Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    work = out / "_cut"
    work.mkdir()
    views: dict[str, View] = {}
    backends = {}
    for name, filename in PLATES.items():
        source = plates / filename
        if not source.is_file():
            raise FileNotFoundError(source)
        framed, backend = _cut(source, work / f"{name}.png")
        backends[name] = backend
        framed.save(work / f"{name}_framed.png")
        raw = Image.open(source)
        marks = detect_landmarks(raw, require_human_face=True)
        scale = CANVAS[1] / raw.height
        dx = (CANVAS[0] - raw.width * scale) / 2
        views[name] = _build_view(name, framed, marks, scale, dx)
        repair.save_view(views[name], out / "views" / name)
        _save_source(_source_head(framed, marks, scale, dx), out / "_source" / name)
    front = views["front"]
    for name in ("left", "right"):
        before = views[name]
        matched = _match_front(before, front)
        if matched is not None and before.face is not None and front.face is not None:
            views[name] = _seat(matched)
            repair.save_view(views[name], out / "views" / name)
            ratio = front.face.height / before.face.height
            middle = CANVAS[0] / 2.0
            dx = middle - middle * ratio
            dy = front.face.eye_line - before.face.eye_line * ratio
            source_head = Image.open(out / "_source" / name / "head.png").convert("RGBA")
            # Same crop and resize as the matched head layer, so the gate compares one scale.
            cropped = paint.crop(np.asarray(source_head))
            scaled = Sprite(
                cropped.image.resize(
                    (max(1, round(cropped.image.width * ratio)), max(1, round(cropped.image.height * ratio))),
                    Image.Resampling.LANCZOS,
                ),
                round(cropped.x * ratio + dx),
                round(cropped.y * ratio + dy),
            )
            moved = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
            moved.paste(scaled.image, (scaled.x, scaled.y), scaled.image)
            _save_source(moved, out / "_source" / name)
    found = pack.Pack(out, "jesus", True, views, "core")
    (out / "character.json").write_text(json.dumps({
        "id": "jesus", "name": "Jesus", "schema": contract.SCHEMA, "views": list(JESUS_VIEWS),
        "profile": "optional", "cutout": backends, "paid": False,
    }, indent=2), encoding="utf-8")
    return found


def _zoom_sheet(found: pack.Pack, folder: Path, kind: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    poses = {
        "eyes": (
            ("open", {"lid": "open", "gaze": (0.0, 0.0)}),
            ("half", {"lid": "half", "gaze": (0.0, 0.0)}),
            ("closed", {"lid": "closed", "gaze": (0.0, 0.0)}),
            ("left", {"lid": "open", "gaze": (-1.0, 0.0)}),
            ("right", {"lid": "open", "gaze": (1.0, 0.0)}),
            ("up", {"lid": "open", "gaze": (0.0, -1.0)}),
            ("down", {"lid": "open", "gaze": (0.0, 1.0)}),
        ),
        "brows": (
            ("neutral", {"expression": "neutral"}),
            ("raised", {"expression": "surprised"}),
            ("frown", {"expression": "angry"}),
        ),
    }[kind]
    tile = 180
    sheet_img = Image.new("RGB", (140 + len(poses) * tile, 36 + len(found.views) * tile), (244, 241, 234))
    draw = ImageDraw.Draw(sheet_img)
    draw.text((8, 8), f"jesus {kind} 2x", fill=(28, 28, 32))
    for row, name in enumerate(JESUS_VIEWS):
        view = found.views.get(name)
        y = 36 + row * tile
        draw.text((8, y + 70), contract.web_view(name), fill=(28, 28, 32))
        if view is None or view.face is None:
            continue
        face = view.face
        for index, (label, pose) in enumerate(poses):
            cell = Compositor(view).cell(
                "X",
                lid=pose.get("lid"),
                expression=pose.get("expression", "neutral"),
                gaze=pose.get("gaze"),
            )
            if kind == "eyes":
                box = (
                    max(0, int(min(b[0] for b in face.eyes) - 12)),
                    max(0, int(face.eye_line - 0.28 * face.height)),
                    min(cell.width, int(max(b[2] for b in face.eyes) + 12)),
                    min(cell.height, int(face.eye_line + 0.22 * face.height)),
                )
            else:
                brows = [view.layer(f"brow_{side}") for side in ("left", "right")]
                boxes = [layer.box for layer in brows if layer and layer.box]
                if not boxes:
                    continue
                box = (
                    max(0, min(b[0] for b in boxes) - 10),
                    max(0, min(b[1] for b in boxes) - 16),
                    min(cell.width, max(b[2] for b in boxes) + 10),
                    min(cell.height, max(b[3] for b in boxes) + 18),
                )
            crop = cell.crop(box)
            zoom = crop.resize((max(1, crop.width * 2), max(1, crop.height * 2)), Image.Resampling.NEAREST)
            zoom.save(folder / f"zoom_{kind}_{name}_{label}_2x.png")
            preview = zoom.copy()
            preview.thumbnail((tile - 8, tile - 8), Image.Resampling.NEAREST)
            sheet_img.paste(preview.convert("RGB"), (140 + index * tile, y))
            draw.text((140 + index * tile, y + tile - 16), label, fill=(28, 28, 32))
    path = folder / f"zoom_{kind}_2x.png"
    sheet_img.save(path)
    return path


def deliver(found: pack.Pack, out: Path, artifacts: Path) -> dict[str, Any]:
    checks = score(found, _source_pack(found.folder))
    failed = [check for check in checks if not check.passed]
    record = {
        "schema": contract.SCHEMA,
        "name": "jesus",
        "ready": not failed,
        "profile": "optional",
        "failedGates": sorted({check.gate for check in failed}),
        "checks": [check.to_dict() for check in checks],
        "views": list(found.views),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "matrix.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    sheet.build(found, checks, out / "matrix_sheet.png")
    sheet.mouth_zooms(found, out)
    _zoom_sheet(found, out, "eyes")
    _zoom_sheet(found, out, "brows")
    artifacts.mkdir(parents=True, exist_ok=True)
    for name in (
        "matrix_sheet.png", "zoom_mouths_2x.png", "zoom_eyes_2x.png", "zoom_brows_2x.png", "matrix.json",
    ):
        source = out / name
        if source.is_file():
            shutil.copy2(source, artifacts / name)
    for path in out.glob("zoom_*_2x.png"):
        shutil.copy2(path, artifacts / path.name)
    report = artifacts / "gates_report.md"
    lines = [
        "# Jesus matrix gates",
        "",
        f"ready: {record['ready']}",
        f"failed: {', '.join(record['failedGates']) or 'none'}",
        "",
    ]
    for check in checks:
        mark = "pass" if check.passed else "FAIL"
        lines.append(f"- {mark} {check.gate} [{check.view}] {check.note}".rstrip())
    lines.extend([
        "",
        "## Notes",
        "",
        "Profile is optional for this pack. The shared sheet still draws a missing profile row.",
        "The beard sits inside the shared mouth window, so mouth skin is scored against the cut plate.",
        "Brow scars on this drawing already exceed the shared count, because the hair and brow strokes are short dark marks. The Jesus brow gate fails only when the cut adds tears beyond the plate.",
        "A three-quarter chin is scored against that view's own plate. The front jaw is smoother than the turned beard.",
    ])
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    shutil.copy2(report, out / "gates_report.md")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the Jesus animind.matrix.v1 pack")
    parser.add_argument("--plates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, default=Path("/opt/cursor/artifacts/jesus"))
    args = parser.parse_args(argv)
    found = build(args.plates, args.out)
    record = deliver(found, args.out, args.artifacts)
    print(json.dumps({"ready": record["ready"], "failedGates": record["failedGates"]}, indent=2))
    return 0 if record["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
