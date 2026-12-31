"""Score a pack against ``contract.LIMITS``. Pixels only: no model, no network."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from . import contract
from .compose import Compositor, ink
from .pack import INK, Pack, Sprite, View

LIMITS = contract.LIMITS


@dataclass
class Check:
    """``marks`` names the columns and rows that failed: ``mouth:D``, ``lid:half``, ``expression:sad``."""

    gate: str
    view: str
    passed: bool
    value: Any = None
    limit: Any = None
    note: str = ""
    marks: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in ("gate", "view", "passed", "value", "limit", "note", "marks")}


def _round(value: float) -> float:
    return round(float(value), 4)


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def skin_mask(view: View) -> np.ndarray:
    """Skin of this view. Hair and the backdrop are out. A head with no warm skin uses its opaque pixels."""
    head = view.head_canvas
    cached = getattr(view, "_skin_mask", None)
    if cached is not None and cached.shape == head.shape[:2]:
        return cached
    opaque = head[..., 3] >= 250
    tone = skin_tone(view)
    if tone is None:
        skin = head[..., 3] >= 200
    else:
        lab = _lab(head[..., :3])
        delta = np.linalg.norm(lab - tone, axis=2)
        # Shaded jaw stays near the cheek tone. Hair and the backdrop do not.
        skin = opaque & (delta < 24) & (lab[..., 0] > float(tone[0]) - 28)
        if int(skin.sum()) < 200:
            skin = head[..., 3] >= 200
        else:
            # A moustache or a highlight is a hole in the lip, not the edge of the face.
            closed = cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)
            skin = closed & (head[..., 3] >= 200)
    view._skin_mask = skin
    return skin


def midline_x(view: View, y: float) -> float | None:
    """X on the nose-to-chin line of this view, at canvas row ``y``."""
    ends = _nose_chin(view)
    if ends is None:
        return None
    nose, chin = ends
    span = chin[1] - nose[1]
    if span < 4:
        return None
    t = (float(y) - nose[1]) / span
    return float(nose[0] + t * (chin[0] - nose[0]))


def lip_edge(view: View, y: float) -> int | None:
    """Skin contour on the side the profile looks toward, at row ``y``."""
    skin = skin_mask(view)
    row = int(np.clip(round(y), 0, skin.shape[0] - 1))
    xs = np.nonzero(skin[row])[0]
    if xs.size == 0:
        return None
    return int(xs.min() if view.look < 0 else xs.max())


def _nose_chin(view: View) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Nose shade and chin centre, both on the skin of this view."""
    face = view.face
    if face is None:
        return None
    head = view.head_canvas
    skin = skin_mask(view)
    unit = face.height
    interior = cv2.erode(skin.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    y0, y1 = int(face.eye_line + 0.22 * unit), int(face.eye_line + 0.55 * unit)
    x0, x1 = int(face.eye_mid - 0.40 * unit), int(face.eye_mid + 0.40 * unit)
    band = np.zeros(skin.shape, bool)
    band[max(0, y0):y1, max(0, x0):x1] = True
    band &= interior
    if int(band.sum()) < 30:
        return None
    light = cv2.cvtColor(head[..., :3], cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    shade = band & (light < float(np.median(light[band])) - 8)
    count, _labels, stats, centres = cv2.connectedComponentsWithStats(shade.astype(np.uint8), 8)
    nose = None
    # A beard shadow can be larger than the nose. On a front or a three-quarter
    # the nose stays near the eye midpoint. A profile nose sticks out, so that
    # view keeps the plain area score.
    reach = None if view.name == "profile" else 0.22 * unit
    for index in range(1, count):
        if stats[index][4] < 20:
            continue
        cx, cy = centres[index]
        if reach is not None and abs(float(cx) - face.eye_mid) > reach:
            continue
        score = float(stats[index][4]) - 2.0 * abs(float(cx) - face.eye_mid)
        if nose is None or score > nose[0]:
            nose = (score, float(cx), float(cy))
    if nose is None:
        return None
    chin_y = int(face.chin)
    centres_x = []
    for row in range(max(0, chin_y - int(0.10 * unit)), min(skin.shape[0], chin_y + 1)):
        xs = np.nonzero(skin[row])[0]
        xs = xs[np.abs(xs - face.eye_mid) < 0.40 * unit]
        if xs.size:
            centres_x.append((float(xs[0] + xs[-1]) / 2, float(row)))
    if len(centres_x) < 3:
        return None
    tail = centres_x[-max(3, len(centres_x) // 3):]
    chin = (float(np.median([item[0] for item in tail])), float(tail[-1][1]))
    return (nose[1], nose[2]), chin


def face_width(view: View) -> float:
    """Face width of this view: a wide skin span between the eyes and the chin."""
    face = view.face
    skin = skin_mask(view)
    widths = []
    for y in range(int(face.eye_line), min(skin.shape[0], int(face.chin) + 1)):
        xs = np.nonzero(skin[y])[0]
        if xs.size:
            widths.append(float(xs[-1] - xs[0]))
    return float(np.percentile(widths, 80)) if widths else float(face.height)


def mustache_mask(view: View) -> np.ndarray:
    """Moustache of this view. A separate layer wins. Otherwise a wide pale mass under the nose."""
    cached = getattr(view, "_mustache_mask", None)
    head = view.head_canvas
    if cached is not None and cached.shape == head.shape[:2]:
        return cached
    empty = np.zeros(head.shape[:2], bool)
    face = view.face
    layer = view.layer("mustache")
    if layer is not None:
        mask = layer.mask(view.size, 40)
        if int(mask.sum()) >= 40:
            view._mustache_mask = mask
            return mask
    if face is None:
        view._mustache_mask = empty
        return empty
    unit = face.height
    lab = cv2.cvtColor(head[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)
    y0, y1 = int(face.eye_line + 0.42 * unit), int(face.eye_line + 0.88 * unit)
    x0, x1 = int(face.eye_mid - 0.50 * unit), int(face.eye_mid + 0.50 * unit)
    y0, x0 = max(0, y0), max(0, x0)
    y1, x1 = min(head.shape[0], y1), min(head.shape[1], x1)
    pale = np.zeros(head.shape[:2], bool)
    region = head[y0:y1, x0:x1]
    pale[y0:y1, x0:x1] = (region[..., 3] >= 250) & (chroma[y0:y1, x0:x1] < 16) & (lab[y0:y1, x0:x1, 0] > 145)
    pale = cv2.morphologyEx(pale.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    count, labels, stats, centres = cv2.connectedComponentsWithStats(pale.astype(np.uint8), 8)
    best = None
    for index in range(1, count):
        if stats[index][4] < 0.045 * unit * unit:
            continue
        if not stats[index][0] <= face.eye_mid <= stats[index][0] + stats[index][2]:
            continue
        if best is None or stats[index][4] > stats[best][4]:
            best = index
    mask = empty if best is None else labels == best
    if mask.any():
        cols = np.nonzero(mask.any(0))[0]
        if cols.size < 0.28 * max(face_width(view), 1):
            mask = empty
    if not mask.any():
        mask = _dark_mustache(view)
    view._mustache_mask = mask
    return mask


def _dark_mustache(view: View) -> np.ndarray:
    """A brown or black moustache under the nose. A thin mouth line is not wide enough."""
    empty = np.zeros(view.head_canvas.shape[:2], bool)
    face = view.face
    if face is None:
        return empty
    head = view.head_canvas
    unit = face.height
    light = cv2.cvtColor(head[..., :3], cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    y0, y1 = int(face.eye_line + 0.40 * unit), int(face.eye_line + 0.78 * unit)
    x0, x1 = int(face.eye_mid - 0.42 * unit), int(face.eye_mid + 0.42 * unit)
    y0, x0 = max(0, y0), max(0, x0)
    y1, x1 = min(head.shape[0], y1), min(head.shape[1], x1)
    cheek = light[max(0, int(face.eye_line + 0.18 * unit)):max(1, int(face.eye_line + 0.36 * unit)), x0:x1]
    cheek_px = cheek[head[max(0, int(face.eye_line + 0.18 * unit)):max(1, int(face.eye_line + 0.36 * unit)), x0:x1, 3] >= 250]
    if cheek_px.size < 20:
        return empty
    tone = float(np.median(cheek_px))
    hair = np.zeros(head.shape[:2], bool)
    hair[y0:y1, x0:x1] = (head[y0:y1, x0:x1, 3] >= 250) & (light[y0:y1, x0:x1] < tone - 28)
    hair = cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 9), np.uint8)).astype(bool)
    width = max(face_width(view), 1.0)
    found = _wide_dark(hair, face, unit, width)
    if found is not None:
        return found
    # A beard joins the moustache, so the blob is taller than a moustache.
    # The upper band still holds the moustache, and a bare mouth sits lower.
    upper = hair.copy()
    upper[int(face.eye_line + 0.64 * unit):] = False
    found = _wide_dark(upper, face, unit, width)
    return empty if found is None else found


def _wide_dark(hair: np.ndarray, face, unit: float, width: float) -> np.ndarray | None:
    """The wide dark mass that covers the eye midpoint. A thin mouth line is too short."""
    count, labels, stats, _centres = cv2.connectedComponentsWithStats(hair.astype(np.uint8), 8)
    best = None
    for index in range(1, count):
        if stats[index][4] < 0.012 * unit * unit:
            continue
        if stats[index][2] < 0.22 * width:
            continue
        if stats[index][3] > 0.28 * unit or stats[index][3] < max(6, 0.05 * unit):
            continue
        if not stats[index][0] <= face.eye_mid <= stats[index][0] + stats[index][2]:
            continue
        if best is None or stats[index][4] > stats[best][4]:
            best = index
    return None if best is None else labels == best


def mustache_edge(view: View) -> float | None:
    """Lower edge of the moustache on the mouth columns. None when this view has no moustache."""
    face = view.face
    mask = mustache_mask(view)
    if face is None or not mask.any():
        return None
    mid, half = face.eye_mid, 0.18 * face.height
    bottoms = []
    for x in range(max(0, int(mid - half)), min(mask.shape[1], int(mid + half))):
        rows = np.nonzero(mask[:, x])[0]
        if rows.size:
            bottoms.append(int(rows.max()))
    if len(bottoms) < 8:
        return None
    return float(np.median(bottoms))


def mustache_covers_mouth(view: View) -> bool:
    """True when the moustache sits over the mouth band, so the head must stay untouched."""
    face = view.face
    edge = mustache_edge(view)
    if face is None or edge is None:
        return False
    return edge > face.eye_line + 0.55 * face.height


def face_landmarks(view: View) -> dict[str, float] | None:
    """Nose tip, chin tip, and the mouth seat of this view.

    The seat sits on the nose-tip column, 37.5% of the way down to the chin tip.
    A profile uses the philtrum, just behind the nose tip, so the mouth stays on the lip.
    """
    face = view.face
    ends = _nose_chin(view)
    if face is None or ends is None:
        return None
    head = view.head_canvas
    skin = skin_mask(view)
    light = cv2.cvtColor(head[..., :3], cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    unit = face.height
    shade = ends[0]
    y0, y1 = int(shade[1] - 0.16 * unit), int(shade[1] + 0.22 * unit)
    x0, x1 = int(shade[0] - 0.22 * unit), int(shade[0] + 0.22 * unit)
    y0, x0 = max(0, y0), max(0, x0)
    y1, x1 = min(light.shape[0], y1), min(light.shape[1], x1)
    cheek_row = min(light.shape[0] - 1, int(face.eye_line + 0.55 * unit))
    cheek_px = light[cheek_row, x0:x1][skin[cheek_row, x0:x1]]
    if cheek_px.size < 8:
        return None
    cheek = float(np.median(cheek_px))
    dark = np.zeros(light.shape, bool)
    dark[y0:y1, x0:x1] = skin[y0:y1, x0:x1] & (light[y0:y1, x0:x1] < cheek - 12)
    count, labels, stats, centres = cv2.connectedComponentsWithStats(dark.astype(np.uint8), 8)
    best = None
    for index in range(1, count):
        if stats[index][4] < 12:
            continue
        dist = abs(float(centres[index][0]) - shade[0]) + abs(float(centres[index][1]) - shade[1])
        if best is None or dist < best[0]:
            best = (dist, index)
    if best is None:
        return None
    ys, xs = np.nonzero(labels == best[1])
    tip_y = float(ys.max())
    tip_x = float(shade[0])
    if view.name == "front":
        low = ys >= tip_y - max(2.0, 0.03 * unit)
        if np.any(low):
            tip_x = float(xs[low].mean())
    if view.name == "profile":
        band = skin[max(0, int(tip_y - 0.08 * unit)):int(tip_y + 0.02 * unit)]
        cols = np.nonzero(band.any(0))[0]
        if cols.size == 0:
            return None
        tip_x = float(cols.min() if view.look < 0 else cols.max())
    chin_y = None
    chin_x = None
    for y in range(min(skin.shape[0] - 1, int(face.chin) + 4), int(tip_y), -1):
        xs_s = np.nonzero(skin[y])[0]
        near = xs_s[np.abs(xs_s - shade[0]) < 0.28 * unit]
        if near.size >= 6:
            chin_y = float(y)
            chin_x = float((near[0] + near[-1]) / 2)
            break
    if chin_y is None or chin_y - tip_y < 8:
        return None
    seat_y = tip_y + LIMITS.mouth_nose_chin * (chin_y - tip_y)
    # A moustache covers the mouth. The seat is then the lower edge of that moustache.
    # A chin beard can sit in the same layer and still leave the mouth seat on bare skin.
    edge = mustache_edge(view)
    if edge is not None:
        mask = mustache_mask(view)
        rows = np.nonzero(mask.any(axis=1))[0]
        top = float(rows.min()) if rows.size else edge
        if top <= seat_y + 2:
            rest = view.mouth("X")
            drop = 2.0 if rest is None or rest.box is None else max(2.0, 0.40 * (rest.box[3] - rest.box[1]))
            seat_y = edge + drop
    seat_x = tip_x
    if view.name == "profile":
        # The nose tip sticks out past the lip. The philtrum is the lip column just behind it.
        edge = lip_edge(view, seat_y)
        rest = view.mouth("X")
        half = 0.0 if rest is None or rest.box is None else (rest.box[2] - rest.box[0]) / 2
        if edge is None:
            return None
        inset = half + 2.0
        seat_x = edge + inset if view.look < 0 else edge - inset
    # A profile nose sticks out past the chin, so the mouth stays level.
    tilt = 0.0 if view.name == "profile" else float(np.degrees(np.arctan2(chin_y - tip_y, chin_x - tip_x)) - 90.0)
    return {
        "noseX": tip_x, "noseY": tip_y, "chinX": chin_x, "chinY": chin_y,
        "seatX": float(seat_x), "seatY": float(seat_y), "tilt": tilt, "width": face_width(view),
    }


def mouth_angle(sprite: Sprite | None) -> float | None:
    """Long-axis angle of the drawn mouth, degrees, positive when the right side drops."""
    if sprite is None or not sprite.drawn:
        return None
    pixels = sprite.array
    ys, xs = np.nonzero(pixels[..., 3] >= INK)
    if xs.size < 8:
        return None
    pts = np.stack([xs, ys], 1).astype(np.float32)
    _mean, eig = cv2.PCACompute(pts, mean=None)
    return float(np.degrees(np.arctan2(float(eig[0, 1]), float(eig[0, 0]))))


def mouth_anchor(view: View) -> Check:
    """Mouth centre on the seat of this view, square to the face axis.

    Without a moustache the seat is the nose-tip column, 35-40% down to the chin.
    With a moustache the seat is the lower edge of that moustache.
    """
    face = view.face
    marks = face_landmarks(view)
    if face is None or face.mouth is None or marks is None:
        return Check("mouth_anchor", view.name, False, None, None, "no nose or chin")
    limit = LIMITS.mouth_anchor * marks["width"]
    dx = face.mouth[0] - marks["seatX"]
    dy = face.mouth[1] - marks["seatY"]
    dist = float(np.hypot(dx, dy))
    notes = []
    bad = []
    if dist > limit:
        notes.append(f"mouth {dist:.0f}px from the nose-chin seat")
        bad.append("mouth:X")
    angle = mouth_angle(view.mouth("X"))
    if angle is not None and abs(angle - marks["tilt"]) > 8:
        notes.append(f"mouth tilt {angle:.0f} deg, face {marks['tilt']:.0f} deg")
        bad.append("mouth:X")
    smile = view.mouth("smile")
    if smile is not None and smile.box is not None:
        wide = (smile.box[2] - smile.box[0]) >= 2.0 * max(1, smile.box[3] - smile.box[1])
        smile_angle = mouth_angle(smile) if wide else None
        if smile_angle is not None and abs(smile_angle - marks["tilt"]) > 8:
            notes.append(f"smile tilt {smile_angle:.0f} deg, face {marks['tilt']:.0f} deg")
            bad.append("mouth:smile")
    return Check(
        "mouth_anchor", view.name, not notes, [_round(dist), _round(limit)],
        _round(limit), "; ".join(notes),
        bad,
    )


def skin_tone(view: View) -> np.ndarray | None:
    """Median Lab of the lit cheeks and nose. None when the view has no warm skin (a robot)."""
    face = view.face
    if face is None:
        return None
    unit = face.height
    y0, y1 = int(face.eye_line + 0.12 * unit), int(face.eye_line + 0.45 * unit)
    x0, x1 = (int(face.eye_mid + side * 0.6 * unit) for side in (-1, 1))
    patch = view.head_canvas[max(0, y0):y1, max(0, x0):x1]
    if patch.size == 0:
        return None
    lab = _lab(patch[..., :3])
    warm = (patch[..., 3] >= 250) & (lab[..., 1] > 3) & (lab[..., 2] > 6) & (lab[..., 0] > 30)
    if warm.sum() < 50:
        return None
    pixels = lab[warm]
    lit = pixels[pixels[:, 0] >= np.percentile(pixels[:, 0], 40)]
    return np.median(lit, axis=0)


# ------------------------------------------------------------------ one view

def missing(view: View) -> list[str]:
    """Contract parts this view does not have."""
    gone = [name for name in contract.HEAD_LAYERS if view.layer(name) is None]
    if not view.layer("neck") and not _neck_in_torso(view):
        gone.append("neck")
    if view.eyes_track:
        gone += [name for name in contract.TRACKING_EYE_LAYERS if view.layer(name) is None]
    gone += [name for name in contract.LID_LAYERS if view.layer(name) is None]
    brows = ("brow_right",) if view.name == "profile" else contract.BROW_LAYERS
    if view.name == "profile":
        gone += [] if any(view.layer(name) for name in contract.BROW_LAYERS) else list(brows)
    else:
        gone += [name for name in brows if view.layer(name) is None]
    gone += [f"mouth_{name}" for name in contract.MOUTHS if view.mouth(name) is None or _flat_mouth(view, view.mouth(name))]
    gone += [f"rest_{name}" for name, recipe in contract.EXPRESSIONS.items() if view.mouth(recipe.mouth) is None]
    if view.face is None:
        gone.append("eye_anchors")
    return gone


def _neck_in_torso(view: View) -> bool:
    torso, head = view.layer("torso"), view.layer("head")
    if not torso or not head:
        return False
    both = (torso.mask(view.size)) & (view.head_canvas[..., 3] >= INK)
    return int(both.sum()) >= 200


def _flat_mouth(view: View, sprite: Sprite | None) -> bool:
    """True when the drawn mouth is a line: under 2px, or under 0.015 F."""
    if sprite is None or sprite.box is None:
        return False
    height = sprite.box[3] - sprite.box[1]
    if height < LIMITS.mouth_min_px:
        return True
    face = view.face
    return bool(face and height / face.height < LIMITS.mouth_min_height)


def completeness(view: View) -> Check:
    gone = missing(view)
    marks = [f"mouth:{name[6:]}" for name in gone if name.startswith("mouth_")]
    marks += [f"expression:{name[5:]}" for name in gone if name.startswith("rest_")]
    marks += [f"lid:{state}" for state, name in (("half", "eyes_half"), ("closed", "eyes_closed")) if name in gone]
    return Check("completeness", view.name, not gone, len(gone), 0, ", ".join(gone), marks)


def anchors(view: View) -> Check:
    face = view.face
    if face is None or face.mouth is None:
        return Check("anchors", view.name, False, None, None, "no eye or mouth anchor")
    unit = face.height
    notes = []
    along = (face.mouth[1] - face.eye_line) / unit
    low, high = LIMITS.mouth_along
    if not low <= along <= high:
        notes.append(f"mouth at {along:.2f} of eyes-to-chin")
    offset = (face.mouth[0] - face.eye_mid) / unit
    if view.look == 0:
        if abs(offset) > LIMITS.mouth_front_offset:
            notes.append(f"mouth {offset:+.2f} F off the midline")
    elif view.name != "profile":
        marks = face_landmarks(view)
        if marks is None:
            notes.append("no nose or chin")
        else:
            drift = face.mouth[0] - marks["seatX"]
            if abs(drift) > LIMITS.mouth_anchor * marks["width"]:
                notes.append(f"mouth {drift:+.0f}px off the nose-chin seat")
    seats = {(s.x + s.image.width / 2, s.y + s.image.height / 2) for s in view.visemes.values()}
    if seats:
        spread = max(max(p[i] for p in seats) - min(p[i] for p in seats) for i in (0, 1))
        if spread > 0.02 * unit:
            notes.append(f"visemes move {spread:.0f}px between shapes")
    return Check("anchors", view.name, not notes, [_round(along), _round(offset)],
                 {"along": list(LIMITS.mouth_along), "front": LIMITS.mouth_front_offset, "midline": LIMITS.mouth_midline}, "; ".join(notes))


def _mouths(view: View) -> Iterable[tuple[str, str, Sprite]]:
    """(mark, limit key, sprite) for every viseme, the smile and every resting mouth."""
    for name in contract.VISEMES:
        if sprite := view.mouth(name):
            yield f"mouth:{name}", name, sprite
    if sprite := view.mouth(contract.SMILE):
        yield "mouth:smile", "rest", sprite
    for name, recipe in contract.EXPRESSIONS.items():
        if sprite := view.mouth(recipe.mouth):
            yield f"expression:{name}", "rest", sprite


def mouth_inside(view: View) -> Check:
    face = view.face
    if face is None:
        return Check("mouth_inside", view.name, False, None, LIMITS.mouth_outside, "no face")
    skin = skin_mask(view)
    dist = cv2.distanceTransform(skin.astype(np.uint8), cv2.DIST_L2, 5)
    margin = max(2.0, LIMITS.mouth_edge * face.height)
    worst, marks, notes = 0.0, [], []
    for mark, _key, sprite in _mouths(view):
        drawn = sprite.mask(view.size)
        if not drawn.any():
            continue
        cover = mustache_mask(view)
        out = float((drawn & ~skin & ~cover).sum()) / max(1, int(drawn.sum()))
        worst = max(worst, out)
        too_wide = (sprite.box[2] - sprite.box[0]) / face.height > LIMITS.mouth_width
        low = sprite.box[3] > face.chin - 0.02 * face.height or sprite.box[1] < face.eye_line
        # A mouth tucked under a moustache sits on that edge. The edge is not the side of the face.
        close = view.name != "profile" and not mustache_covers_mouth(view) and float(dist[drawn].min()) < margin
        ahead = view.name == "profile" and _ahead_of_lip(view, drawn)
        if out > LIMITS.mouth_outside or too_wide or low or close or ahead:
            marks.append(mark)
            if ahead:
                notes.append(f"{mark} sits in front of the lip")
            elif close:
                notes.append(f"{mark} is on the face edge")
            elif out > LIMITS.mouth_outside:
                notes.append(f"{mark} leaves the skin")
    note = "; ".join(notes) if notes else ("mouth leaves the face: " + ", ".join(marks) if marks else "")
    return Check("mouth_inside", view.name, not marks, _round(worst), LIMITS.mouth_outside, note, marks)


def _ahead_of_lip(view: View, drawn: np.ndarray) -> bool:
    """True when a profile mouth crosses the lip contour or floats off the lip."""
    rows = np.nonzero(drawn.any(axis=1))[0]
    if rows.size == 0 or view.face is None:
        return True
    skin = skin_mask(view)
    gap = []
    for row in rows:
        xs_skin = np.nonzero(skin[int(row)])[0]
        edge = None if xs_skin.size == 0 else int(xs_skin.min() if view.look < 0 else xs_skin.max())
        xs = np.nonzero(drawn[row])[0]
        if edge is None or xs.size == 0:
            return True
        if view.look < 0:
            if int(xs.min()) < edge:
                return True
            gap.append(int(xs.min()) - edge)
        else:
            if int(xs.max()) > edge:
                return True
            gap.append(edge - int(xs.max()))
    # The lip is the front of the profile. A mouth parked on the cheek is behind it, not on it.
    return bool(gap) and float(np.median(gap)) > 0.16 * view.face.height


def mouth_halo(view: View) -> Check:
    """Skin around the mouth stays the cheek. A pale or green inpaint halo fails.

    Cel shading may darken the chin. That is not a halo. A halo is lighter than the cheek,
    or distinctly green against warm skin.
    """
    face = view.face
    if face is None or face.mouth is None:
        return Check("mouth_halo", view.name, False, None, LIMITS.mouth_halo, "no mouth seat")
    head = view.head_canvas
    mx, my = face.mouth
    unit = face.height
    y0, y1 = max(0, int(my - 0.22 * unit)), min(head.shape[0], int(my + 0.22 * unit))
    x0, x1 = max(0, int(mx - 0.34 * unit)), min(head.shape[1], int(mx + 0.34 * unit))
    patch = head[y0:y1, x0:x1]
    if patch.size == 0:
        return Check("mouth_halo", view.name, False, None, LIMITS.mouth_halo, "no mouth neighbourhood")
    inner_y, inner_x = int(0.10 * unit), int(0.16 * unit)
    ring = np.ones(patch.shape[:2], bool)
    ring[inner_y:max(inner_y, patch.shape[0] - inner_y), inner_x:max(inner_x, patch.shape[1] - inner_x)] = False
    core = ~ring
    skin = skin_mask(view)[y0:y1, x0:x1]
    ring &= skin & (patch[..., 3] >= INK)
    core &= skin & (patch[..., 3] >= INK)
    if int(ring.sum()) < 30 or int(core.sum()) < 30:
        return Check("mouth_halo", view.name, False, None, LIMITS.mouth_halo, "no skin around the mouth")
    ref = np.median(patch[..., :3][ring], axis=0)
    core_med = np.median(patch[..., :3][core], axis=0)
    ref_lab = cv2.cvtColor(np.uint8([[ref]]), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
    core_lab = cv2.cvtColor(np.uint8([[core_med]]), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
    pale = float(core_lab[0] - ref_lab[0])
    pix = patch[..., :3][core].astype(np.int16)
    green = float(((pix[:, 1] > pix[:, 0] + 8) & (pix[:, 1] > pix[:, 2] + 4)).mean())
    notes = []
    if pale > LIMITS.mouth_halo:
        notes.append(f"mouth skin is {pale:.1f} Lab lighter than the cheek")
    if green > 0.35:
        notes.append("green halo around the mouth")
    return Check(
        "mouth_halo", view.name, not notes, [_round(pale), _round(green)],
        LIMITS.mouth_halo, "; ".join(notes),
    )


def _lip_share(sprite: Sprite) -> float:
    """Dark maroon counts. The approved mouths are drawn near (34, 18, 20), not as bright red."""
    ink = _ink_pixels(sprite)
    if ink.size == 0:
        return 0.0
    rgb = ink.astype(np.int16)
    lip = (rgb[:, 0] > rgb[:, 1] + 4) & (rgb[:, 0] > rgb[:, 2]) & (rgb[:, 0] >= 12) & (rgb[:, 0] < 220)
    return float(lip.mean())


def _broken_stroke(sprite: Sprite) -> bool:
    """A thin mouth fails when the stroke breaks into separate pieces."""
    # A faint original line can fall under the ink cut and look split. Count the visible stroke.
    drawn = (sprite.array[..., 3] >= 64).astype(np.uint8)
    count, _labels, stats, _centres = cv2.connectedComponentsWithStats(drawn, 8)
    pieces = [int(stats[index][4]) for index in range(1, count) if stats[index][4] >= 3]
    return len(pieces) > 1


def _stroke_jump(sprite: Sprite) -> float:
    """Share of stroke rows whose left or right edge jumps by 2px or more."""
    drawn = sprite.array[..., 3] >= INK
    rows = np.nonzero(drawn.any(axis=1))[0]
    if rows.size < 3:
        return 0.0
    left, right = [], []
    for y in rows:
        xs = np.nonzero(drawn[int(y)])[0]
        left.append(int(xs[0]))
        right.append(int(xs[-1]))
    jump = (np.abs(np.diff(left)) >= 2) | (np.abs(np.diff(right)) >= 2)
    return float(jump.mean())


def _flat_fill(sprite: Sprite) -> bool:
    """A flat cutout is dark and nearly grey. A dark maroon mouth still has chroma."""
    ink = _ink_pixels(sprite)
    if ink.size == 0:
        return True
    rgb = ink.astype(np.int16)
    dark = rgb.max(axis=1) < 50
    chroma = rgb.max(axis=1) - rgb.min(axis=1)
    # A drawn mouth keeps more than two colours. A cutout is one fill.
    uniform = len(np.unique(rgb.reshape(-1, 3), axis=0)) <= 2
    return (
        uniform
        and float(dark.mean()) >= 0.80
        and float((chroma < 12).mean()) >= 0.80
        and float((rgb.max(axis=1) > 140).mean()) < 0.02
    )


def mouth_lip(view: View) -> Check:
    """A mouth keeps lip colour. A flat fill, a bare line, or a profile sticker on the lip fails."""
    face = view.face
    marks, notes = [], []
    worst = 1.0
    for mark, _key, sprite in _mouths(view):
        share = _lip_share(sprite)
        worst = min(worst, share)
        flat = _flat_fill(sprite)
        thin = sprite.box is not None and face is not None and (sprite.box[3] - sprite.box[1]) < 0.06 * face.height
        sticker = False
        if view.name == "profile" and face is not None and sprite.box is not None and not thin:
            drawn = sprite.mask(view.size)
            gaps = []
            for row in np.nonzero(drawn.any(axis=1))[0]:
                edge = lip_edge(view, float(row))
                xs = np.nonzero(drawn[int(row)])[0]
                if edge is None or xs.size == 0:
                    sticker = True
                    break
                gaps.append((int(xs.min()) - edge) if view.look < 0 else (edge - int(xs.max())))
            sticker = bool(gaps) and float(np.median(gaps)) < 0.06 * face.height
        jagged = thin and _broken_stroke(sprite)
        if flat or share < LIMITS.mouth_lip or sticker or jagged:
            marks.append(mark)
            if sticker:
                notes.append(f"{mark} is a sticker on the lip")
            elif flat:
                notes.append(f"{mark} is a flat mouth")
            elif jagged:
                notes.append(f"{mark} is a jagged line")
            else:
                notes.append(f"{mark} has no lip colour")
    return Check(
        "mouth_lip", view.name, not marks, _round(worst if worst < 1 else 0.0),
        LIMITS.mouth_lip, "; ".join(notes), marks,
    )


def _jaw_stair(view: View) -> float | None:
    """Share of chin steps that stay flat and then jump by 2px or more.

    The contour is the skin of this view. A jump larger than 8px is hair or a collar,
    not the chin. A smooth curve may step by 2px; a stair stays flat and then jumps.
    """
    face = view.face
    if face is None or face.mouth is None:
        return None
    skin = skin_mask(view)
    shares = []
    y0, y1 = int(face.mouth[1]), min(skin.shape[0] - 1, int(face.chin) + 2)
    for side in ("left", "right"):
        xs = []
        for y in range(y0, y1):
            row = np.nonzero(skin[y])[0]
            if row.size >= 4:
                xs.append(float(row[0] if side == "left" else row[-1]))
        if len(xs) < 8:
            continue
        step = np.abs(np.diff(np.asarray(xs)))
        counted = 0
        stairs = 0
        for index in range(1, len(step)):
            if step[index] > 8 or step[index - 1] > 8:
                continue
            counted += 1
            if step[index - 1] == 0 and 2 <= step[index] <= 8:
                stairs += 1
        if counted >= 8:
            shares.append(stairs / counted)
    return None if not shares else max(shares)


def jaw_edge(pack: Pack, reference: Pack | None = None) -> list[Check]:
    """The chin contour stays as smooth as the front jaw and as the original head sprite."""
    front = pack.views.get("front")
    front_stair = None if front is None else _jaw_stair(front)
    checks = []
    for name, view in pack.views.items():
        stair = _jaw_stair(view)
        if stair is None:
            checks.append(Check("jaw_edge", name, False, None, LIMITS.jaw_stair, "no chin contour"))
            continue
        notes = []
        if stair > LIMITS.jaw_stair:
            notes.append(f"chin contour jumps on {stair:.2f} of its steps")
        if front_stair is not None and name != "front" and stair > front_stair + 0.05:
            notes.append(f"chin contour is rougher than the front jaw ({stair:.2f} vs {front_stair:.2f})")
        original = None if reference is None or name not in reference.views else _jaw_stair(reference.views[name])
        if original is not None and stair > original + 0.04:
            notes.append(f"chin contour is rougher than the original sprite ({stair:.2f} vs {original:.2f})")
        checks.append(Check("jaw_edge", name, not notes, _round(stair), LIMITS.jaw_stair, "; ".join(notes)))
    return checks


def mouth_style(pack: Pack) -> list[Check]:
    """Each mouth keeps the front set's palette and drawing: lip, teeth, tongue."""
    front = pack.views.get("front")
    checks = []
    for name, view in pack.views.items():
        if front is None:
            checks.append(Check("mouth_style", name, False, None, LIMITS.mouth_palette, "no front mouth set"))
            continue
        marks, notes, worst = [], [], 0.0
        for mark, key, sprite in _mouths(view):
            code = mark.split(":", 1)[1]
            reference = front.mouth(code) if key != "rest" else front.mouth(contract.expression(code).mouth)
            if reference is None:
                reference = front.mouth("D") or front.mouth("X")
            reason, delta = _style_fault(sprite, reference)
            worst = max(worst, delta)
            if reason:
                marks.append(mark)
                notes.append(f"{mark} {reason}")
        checks.append(Check(
            "mouth_style", name, not marks, _round(worst), LIMITS.mouth_palette,
            "; ".join(notes), marks,
        ))
    return checks


def _ink_pixels(sprite: Sprite) -> np.ndarray:
    pixels = sprite.array
    drawn = pixels[..., 3] >= INK
    return pixels[..., :3][drawn]


def _style_fault(sprite: Sprite, reference: Sprite | None) -> tuple[str, float]:
    ink = _ink_pixels(sprite)
    if ink.size == 0:
        return "is empty", 0.0
    rgb = ink.astype(np.int16)
    flat = float((rgb.max(axis=1) < 50).mean()) >= 0.92 and float((rgb.max(axis=1) > 140).mean()) < 0.02
    green = float(((rgb[:, 1] > rgb[:, 0] + 2) & (rgb[:, 1] > rgb[:, 2] + 2)).mean()) > 0.08
    pale = float(np.median(rgb.max(axis=1))) > 90 and float(np.median(rgb.max(axis=1) - rgb.min(axis=1))) < 22
    teeth = float((rgb.max(axis=1) > 140).mean())
    delta = 0.0
    if reference is not None and reference.drawn:
        other = _ink_pixels(reference)
        if other.size:
            delta = float(np.linalg.norm(np.median(_lab(ink.reshape(-1, 1, 3)).reshape(-1, 3), axis=0) - np.median(_lab(other.reshape(-1, 1, 3)).reshape(-1, 3), axis=0)))
            ref_teeth = float((other.astype(np.int16).max(axis=1) > 140).mean())
            if ref_teeth >= 0.05 and teeth < 0.02:
                return "has no teeth", delta
    if flat:
        return "is a flat black mouth", delta
    if green or pale:
        return "is outside the lip palette", delta
    if delta > LIMITS.mouth_palette:
        return "leaves the front palette", delta
    return "", delta


def mouth_open(view: View) -> Check:
    face = view.face
    if face is None:
        return Check("mouth_open", view.name, False, None, None, "no face")
    shares, marks = {}, []
    # A three-quarter mouth is placed larger. The limit is the drawing, not that placement scale.
    scale = float((view.document or {}).get("mouthScale") or 1.0)
    if scale <= 0:
        scale = 1.0
    for mark, key, sprite in _mouths(view):
        height = sprite.box[3] - sprite.box[1]
        share = height / face.height / scale
        shares[mark] = _round(share)
        if share > LIMITS.mouth_open[key] or _flat_mouth(view, sprite):
            marks.append(mark)
    return Check("mouth_open", view.name, not marks, shares, LIMITS.mouth_open, ", ".join(marks), marks)


def mouth_range(view: View) -> Check:
    face, rest, wide = view.face, view.mouth("X"), view.mouth("D")
    if face is None or rest is None or wide is None:
        return Check("mouth_range", view.name, False, None, LIMITS.mouth_range, "no X or D")
    gain = ((wide.box[3] - wide.box[1]) - (rest.box[3] - rest.box[1])) / face.height
    passed = gain >= LIMITS.mouth_range
    return Check("mouth_range", view.name, passed, _round(gain), LIMITS.mouth_range, "" if passed else "speech barely opens", [] if passed else ["mouth:D"])


def _mouth_zone(view: View) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Where a mouth can be, on the bare head: under the nose, over the chin, without the moustache."""
    face = view.face
    if face is None or face.mouth is None:
        return None
    unit, (mx, my) = face.height, face.mouth
    half = 0.26 * unit
    x0, x1 = int(mx - half), int(mx + half)
    y0, y1 = int(my - 0.10 * unit), int(min(my + 0.17 * unit, face.chin - 0.10 * unit))
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(view.size[0], x1), min(view.size[1], y1)
    if x1 - x0 < 8 or y1 - y0 < 6:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    zone = ((xx - mx) / half) ** 2 + ((yy - (y0 + y1) / 2) / ((y1 - y0) / 2)) ** 2 <= 1
    zone &= view.head_canvas[y0:y1, x0:x1, 3] >= 250
    # On a three-quarter the jaw contour can enter the seated mouth zone. It is not a painted mouth.
    if view.name in ("left", "right"):
        interior = cv2.erode(skin_mask(view).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        zone &= interior[y0:y1, x0:x1]
    # A moustache painted on the head is not a mouth line. The layer, when present, is the same hair.
    hair = mustache_mask(view)[y0:y1, x0:x1]
    moustache = view.layer("mustache")
    if moustache:
        hair = hair | (moustache.on(view.size)[y0:y1, x0:x1, 3] > 20)
    if hair.any():
        zone &= ~cv2.dilate(hair.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    edge = mustache_edge(view)
    if edge is not None and mustache_covers_mouth(view):
        # The dark rim under a covering moustache is hair shade, not a mouth left on the skin.
        zone &= yy > edge + 1
    return zone, (x0, y0, x1, y1)


def erased_mouth_stats(view: View) -> tuple[float, float] | None:
    """(ink share, smear share) of the bare skin under the mouth.

    Ink is a painted line darker than the skin around it. Smear is a soft slope: cel skin changes
    at hard edges, while a blurred eraser or an inpaint blob changes over many pixels.
    """
    found = _mouth_zone(view)
    if found is None:
        return None
    zone, (x0, y0, x1, y1) = found
    if zone.sum() < 40:
        return None
    unit = view.face.height
    light = _lab(view.head_canvas[y0:y1, x0:x1, :3])[..., 0]
    skin = float(np.median(light[zone]))
    line = (light < 0.62 * skin) & zone
    line = cv2.morphologyEx(line.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)
    sigma = max(1.0, 0.012 * unit)
    soft = cv2.GaussianBlur(light, (0, 0), sigma)
    slope = np.hypot(cv2.Sobel(soft, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(soft, cv2.CV_32F, 0, 1) / 8) * unit
    sharp = np.hypot(cv2.Sobel(light, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(light, cv2.CV_32F, 0, 1) / 8) * unit
    # An edge keeps its slope at full resolution. A smear has the same slope at both scales.
    near_edge = cv2.dilate((sharp > 700).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(5 * sigma) | 1,) * 2)).astype(bool)
    smear = (slope > 120) & ~near_edge & zone
    return float(line.sum() / zone.sum()), float(smear.sum() / zone.sum())


def erased_mouth(view: View) -> Check:
    stats = erased_mouth_stats(view)
    if stats is None:
        return Check("erased_mouth", view.name, True, None, None, "no bare skin to judge")
    line, smear = stats
    notes = []
    if line > LIMITS.ghost_ink:
        notes.append("painted mouth line left on the head")
    if smear > LIMITS.ghost_smear:
        notes.append("blurred patch where the mouth was")
    return Check("erased_mouth", view.name, not notes, [_round(line), _round(smear)], [LIMITS.ghost_ink, LIMITS.ghost_smear], "; ".join(notes))


def single_mouth(view: View) -> Check:
    """The mouth layer adds exactly one mouth: one sprite, its parts touching."""
    face = view.face
    if face is None:
        return Check("single_mouth", view.name, False, None, 1, "no face")
    marks = []
    reach = max(1, int(0.02 * face.height)) * 2 + 1
    for mark, _key, sprite in _mouths(view):
        drawn = (sprite.array[..., 3] >= INK).astype(np.uint8)
        joined = cv2.dilate(np.pad(drawn, reach), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)))
        total, _labels, stats, _centres = cv2.connectedComponentsWithStats(joined, connectivity=8)
        areas = sorted((int(s[4]) for s in stats[1:]), reverse=True)
        if len(areas) > 1 and areas[1] > 0.12 * areas[0]:
            marks.append(mark)
    return Check("single_mouth", view.name, not marks, len(marks), 0, "two mouths: " + ", ".join(marks) if marks else "", marks)


def brow_residue(view: View) -> float:
    """Share of the resting brow still painted on the head under it."""
    head = view.head_canvas
    face = view.face
    worst = 0.0
    if face is None:
        return worst
    ring = max(3, int(0.03 * face.height)) | 1
    for name in contract.BROW_LAYERS:
        brow = view.layer(name)
        if not brow:
            continue
        drawn = brow.mask(view.size, 200)
        x0, y0, x1, y1 = brow.box
        pad = 2 * ring
        window = (slice(max(0, y0 - pad), y1 + pad), slice(max(0, x0 - pad), x1 + pad))
        light = _lab(head[window][..., :3])[..., 0]
        inside = drawn[window] & (head[window][..., 3] >= 250)
        around = cv2.dilate(inside.astype(np.uint8), np.ones((ring, ring), np.uint8)).astype(bool) & ~inside & (head[window][..., 3] >= 250)
        if inside.sum() < 20 or around.sum() < 20:
            continue
        skin = float(np.percentile(light[around], 60))
        colour = float(np.median(_lab(brow.on(view.size)[window][..., :3])[..., 0][inside]))
        if skin - colour < 8:
            continue
        # Painted brow: closer to the brow's own colour than to the skin beside it.
        worst = max(worst, float((light[inside] < (skin + colour) / 2).mean()))
    return worst


def scar_mask(view: View) -> np.ndarray:
    """Torn pixels around the brows and lids of the bare head: many tiny specks left by a hard cut.

    A drawn wrinkle or lash is one long stroke, so only specks count.
    """
    face = view.face
    out = np.zeros((view.size[1], view.size[0]), bool)
    if face is None:
        return out
    unit = face.height
    x0 = max(0, int(min(box[0] for box in face.eyes) - 0.15 * unit)) if face.eyes else 0
    x1 = int(max(box[2] for box in face.eyes) + 0.15 * unit) if face.eyes else view.size[0]
    y0, y1 = max(0, int(face.eye_line - 0.30 * unit)), int(face.eye_line - 0.02 * unit)
    head = view.head_canvas[y0:y1, x0:x1]
    if head.size == 0:
        return out
    light = _lab(head[..., :3])[..., 0]
    speck = np.abs(light - cv2.medianBlur(light, 5)) > 7
    speck &= cv2.erode((head[..., 3] >= 250).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    opening = view.layer("eye_socket") or view.layer("eyes")
    if opening:
        eye = opening.mask(view.size)[y0:y1, x0:x1]
        speck &= ~cv2.dilate(eye.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    total, labels, stats, _centres = cv2.connectedComponentsWithStats(speck.astype(np.uint8), connectivity=8)
    small = [i for i in range(1, total) if stats[i][4] <= max(4, (0.02 * unit) ** 2)]
    out[y0:y1, x0:x1] = np.isin(labels, small)
    return out


def brow_scar(view: View) -> float:
    """Number of specks. A clean head has a handful."""
    total, _labels = cv2.connectedComponents(scar_mask(view).astype(np.uint8), connectivity=8)
    return float(total - 1)


def brows(view: View) -> Check:
    face = view.face
    layers = {side: view.layer(f"brow_{side}") for side in ("left", "right")}
    if face is None or not any(layers.values()):
        return Check("brows", view.name, False, None, None, "no brow layer", ["expression:" + name for name in contract.EXPRESSIONS])
    notes, marks = [], []
    for side, layer in layers.items():
        if not layer:
            continue
        drawn = layer.array[..., 3] >= 200
        ys, xs = np.nonzero(drawn)
        if not ys.size:
            continue
        tight = drawn[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        flat = max(tight[0].mean(), tight[-1].mean()) if tight.shape[0] >= 4 else 0.0
        # On a turned head the far brow ends at the outline of the face. That end is meant to be blunt.
        far = view.look != 0 and side == ("left" if view.look < 0 else "right")
        upright = max(tight[:, 0].mean(), tight[:, -1].mean()) if not far and tight.shape[1] >= 4 and tight.shape[0] > 0.08 * face.height else 0.0
        # A thick brow fills most of its underside. A sliced brow fills a whole edge.
        if flat > 0.92 or upright > 0.9:
            notes.append(f"{side} brow is cut straight ({max(flat, upright):.2f})")
    compositor = Compositor(view)
    opening = view.layer("eye_socket") or view.layer("eyes")
    eye = opening.mask(view.size) if opening else np.zeros((view.size[1], view.size[0]), bool)
    area = max(1, int(eye.sum()))
    solid = view.head_canvas[..., 3] >= INK
    worst, rested = 0.0, None
    for name in contract.EXPRESSIONS:
        placed = compositor.brows(name)
        masks = [ink(part, view.size) for part in placed.values()]
        overlap = sum(float((mask & eye).sum()) for mask in masks) / area
        off = max((float((mask & ~solid).sum()) / max(1, int(mask.sum())) for mask in masks), default=0.0)
        rested = overlap if rested is None else rested
        worst = max(worst, overlap)
        if overlap > max(LIMITS.brow_eye_overlap, rested + 0.01):
            marks.append(f"expression:{name}")
            notes.append(f"{name}: brow enters the eye ({overlap:.2f})")
        elif off > 0.10 and view.name != "profile":
            marks.append(f"expression:{name}")
            notes.append(f"{name}: brow leaves the head")
    scars = brow_scar(view)
    if scars > LIMITS.brow_scar:
        notes.append(f"torn pixels where the brow was cut ({scars:.0f} specks)")
    residue = brow_residue(view)
    if residue > LIMITS.brow_residue:
        notes.append(f"painted brow still on the head ({residue:.2f})")
    return Check("brows", view.name, not notes, {"eyeOverlap": _round(worst), "residue": _round(residue), "scars": int(scars)},
                 {"eyeOverlap": LIMITS.brow_eye_overlap, "residue": LIMITS.brow_residue, "scars": LIMITS.brow_scar}, "; ".join(notes), marks)


def eyes(view: View) -> Check:
    notes, marks, value = [], [], {}
    shut, half = view.layer("eyes_closed"), view.layer("eyes_half")
    if not view.eyes_track:
        return Check("eyes", view.name, bool(shut and half), {"eyesTrack": False}, None, "" if shut and half else "no lid overlay",
                     [f"lid:{state}" for state, layer in (("half", half), ("closed", shut)) if not layer])
    white, iris, socket = (view.layer(name) for name in contract.TRACKING_EYE_LAYERS)
    if not (white and iris and socket):
        return Check("eyes", view.name, False, None, None, "no white, iris or socket layer", ["lid:open"])
    wanted = 1 if view.name == "profile" else 2
    if len(view.face.eyes) < wanted or len(view.face.irises) < wanted:
        notes.append(f"{len(view.face.eyes)} sockets and {len(view.face.irises)} irises")
        marks.append("lid:open")
    opening = socket.mask(view.size)
    pupil = iris.mask(view.size)
    out = float((pupil & ~opening).sum()) / max(1, int(pupil.sum()))
    # The iris layer is a whole disc. The lids hide its top and bottom, so only a sideways escape counts.
    columns = opening.any(axis=0)
    aside = float((pupil & ~columns[None, :]).sum()) / max(1, int(pupil.sum()))
    value["irisHidden"], value["irisAside"] = _round(out), _round(aside)
    if aside > 0.02 or out > max(LIMITS.iris_outside, 0.55):
        notes.append("iris leaves the socket")
        marks.append("lid:open")
    seen = opening & (view.head_canvas[..., 3] >= INK)
    area = max(1, int(seen.sum()))
    if shut:
        bare = float((seen & (~shut.mask(view.size, 200))).sum()) / area
        value["closedBare"] = _round(bare)
        if bare > LIMITS.lid_uncovered:
            notes.append(f"closed lid leaves {bare:.0%} of the eye open")
            marks.append("lid:closed")
        if not _lash(view, shut):
            notes.append("closed lid has no lash line")
            marks.append("lid:closed")
    if half:
        cover = float((seen & (half.mask(view.size, 200))).sum()) / area
        value["halfCover"] = _round(cover)
        if not LIMITS.half_cover[0] <= cover <= LIMITS.half_cover[1]:
            notes.append(f"half lid covers {cover:.0%}")
            marks.append("lid:half")
    if not shut or not half:
        notes.append("lid missing")
        marks += [f"lid:{state}" for state, layer in (("half", half), ("closed", shut)) if not layer]
    return Check("eyes", view.name, not notes, value, {"closedBare": LIMITS.lid_uncovered, "halfCover": list(LIMITS.half_cover)}, "; ".join(notes), sorted(set(marks)))


def _lash(view: View, shut: Sprite) -> bool:
    """A shut eye is drawn: a dark line across most of each opening."""
    canvas = shut.on(view.size)
    light = _lab(canvas[..., :3])[..., 0]
    for box in view.face.eyes:
        x0, y0, x1, y1 = box
        pad = max(3, (y1 - y0) // 2)
        window = (slice(max(0, y0 - pad), y1 + pad), slice(x0, x1))
        drawn = canvas[window][..., 3] >= INK
        if drawn.sum() < 10:
            return False
        lid = float(np.percentile(light[window][drawn], 70))
        dark = (light[window] < 0.72 * lid) & drawn
        if dark.any(axis=0).mean() < 0.45:
            return False
    return True


def cutout(view: View) -> Check:
    """No backdrop left: no halo of backdrop colour or white on the edge, and no uncut frame."""
    notes, value = [], {}
    size = view.size
    for name in ("head", "torso"):
        layer = view.layer(name)
        if not layer:
            continue
        rgba = layer.array
        alpha = rgba[..., 3]
        solid = (alpha >= INK).astype(np.uint8)
        height, width = solid.shape
        # A cut head has air in its corners. A pasted plate does not.
        corner = max(2, min(height, width) // 25)
        corners = [solid[:corner, :corner], solid[:corner, -corner:]]
        if name == "head" and np.mean([c.mean() for c in corners]) > 0.9:
            notes.append(f"{name} is an uncut plate")
        padded = np.pad(solid, 1)
        core = cv2.erode(padded, np.ones((3, 3), np.uint8), iterations=3)[1:-1, 1:-1].astype(bool)
        inner = cv2.erode(padded, np.ones((3, 3), np.uint8), iterations=9)[1:-1, 1:-1].astype(bool)
        edge = (alpha > 60) & ~core
        # The frame cuts a torso at the canvas edge. That is not a halo.
        ys, xs = np.mgrid[0:height, 0:width]
        edge &= (ys + layer.y < size[1] - 4) & (xs + layer.x > 3) & (xs + layer.x < size[0] - 4)
        ring = core & ~inner
        if edge.sum() < 50 or ring.sum() < 50:
            continue
        rgb = rgba[..., :3].astype(np.float32)
        near = cv2.blur(rgb * ring[..., None], (25, 25)) / np.maximum(cv2.blur(ring.astype(np.float32), (25, 25)), 1e-3)[..., None]
        lab, beside = _lab(rgb), _lab(np.clip(near, 0, 255))
        chroma = np.hypot(lab[..., 1], lab[..., 2])
        # Green, magenta or blue screen left on the rim.
        spill = (chroma > 28) & (np.hypot(lab[..., 1] - beside[..., 1], lab[..., 2] - beside[..., 2]) > 26) & ((lab[..., 1] < -14) | (lab[..., 2] < -14) | ((lab[..., 1] > 30) & (lab[..., 2] < 0)))
        white = (lab[..., 0] > 88) & (lab[..., 0] - beside[..., 0] > 30)
        halo = float(((spill | white) & edge).sum()) / int(edge.sum())
        value[name] = _round(halo)
        if halo > LIMITS.halo:
            notes.append(f"{name} edge keeps the backdrop ({halo:.0%})")
    return Check("cutout", view.name, not notes, value, LIMITS.halo, "; ".join(notes))


# ------------------------------------------------------------------ across views

def _skin_span(view: View) -> tuple[float, float] | None:
    """Face width at the cheeks: the warm run of head pixels around the nose."""
    face = view.face
    tone = skin_tone(view)
    y0, y1 = int(face.eye_line + 0.02 * face.height), int(face.eye_line + 0.32 * face.height)
    rows = view.head_canvas[y0:y1]
    if tone is None:
        solid = rows[..., 3] >= INK
        columns = np.nonzero(solid.mean(axis=0) > 0.5)[0]
        return (float(columns[0]), float(columns[-1])) if columns.size else None
    lab = _lab(rows[..., :3])
    warm = (rows[..., 3] >= INK) & (np.hypot(lab[..., 1] - tone[1], lab[..., 2] - tone[2]) < 11) & (lab[..., 0] > 0.45 * tone[0])
    share = warm.mean(axis=0) > 0.35
    gap = max(2, int(0.05 * face.height))
    share = cv2.morphologyEx(share.astype(np.uint8)[None, :], cv2.MORPH_CLOSE, np.ones((1, 2 * gap + 1), np.uint8))[0].astype(bool)
    middle = int(face.eye_mid)
    if not share[middle]:
        near = np.nonzero(share)[0]
        if not near.size:
            return None
        middle = int(near[np.argmin(np.abs(near - middle))])
    left = right = middle
    while left > 0 and share[left - 1]:
        left -= 1
    while right < share.size - 1 and share[right + 1]:
        right += 1
    return float(left), float(right)


def front_skew(view: View) -> float | None:
    """How far the eye midpoint is from the middle of the face, share of the face width."""
    span = _skin_span(view)
    if span is None or span[1] - span[0] < 10:
        return None
    return (view.face.eye_mid - (span[0] + span[1]) / 2) / (span[1] - span[0])


def mirrored_half(view: View) -> float | None:
    """Mean Lab distance between the face and its own flip. Near zero means half a face was pasted twice."""
    face = view.face
    half = int(0.8 * face.height)
    middle = int(round(2 * face.eye_mid)) / 2
    y0, y1 = max(0, int(face.eye_line - 0.5 * face.height)), int(face.chin)
    x0 = int(middle - half)
    if x0 < 0 or x0 + 2 * half > view.size[0]:
        return None
    patch = view.head_canvas[y0:y1, x0:x0 + 2 * half]
    flipped = patch[:, ::-1]
    both = (patch[..., 3] >= INK) & (flipped[..., 3] >= INK)
    if both.sum() < 100:
        return None
    # Best of a few sub-shifts, because the eye midpoint is not on a pixel.
    lab = cv2.GaussianBlur(_lab(patch[..., :3]), (0, 0), 1.0)
    best = min(float(np.linalg.norm(lab - np.roll(lab[:, ::-1], shift, axis=1), axis=2)[both].mean()) for shift in range(-4, 5))
    return best


def same_art(first: View, second: View) -> bool:
    a, b = first.layer("head"), second.layer("head")
    if not a or not b or abs(a.image.width - b.image.width) > 2 or abs(a.image.height - b.image.height) > 2:
        return False
    size = (64, 64)
    one, two = (np.asarray(s.image.resize(size)).astype(np.int16) for s in (a, b))
    return float(np.abs(one - two).mean()) < 3.0


def true_front(pack: Pack) -> Check:
    view = pack.views.get("front")
    if view is None or view.face is None:
        return Check("true_front", "front", False, None, LIMITS.front_skew, "no front view")
    notes, value = [], {}
    for name in ("left", "right"):
        other = pack.views.get(name)
        if other and same_art(view, other):
            notes.append(f"front is the {name} view")
    skew = front_skew(view)
    if skew is not None:
        value["skew"] = _round(skew)
        if abs(skew) > LIMITS.front_skew:
            notes.append(f"face is turned ({skew:+.2f})")
    if len(view.face.eyes) == 2:
        widths = sorted(box[2] - box[0] for box in view.face.eyes)
        value["eyeRatio"] = _round(widths[0] / max(1, widths[1]))
        if value["eyeRatio"] < LIMITS.front_eye_ratio:
            notes.append(f"one eye is narrower ({value['eyeRatio']:.2f})")
    half = mirrored_half(view) if pack.eyes_track else None
    if half is not None:
        value["flipDistance"] = _round(half)
        if half < LIMITS.mirrored_half:
            notes.append("half a face pasted twice")
    return Check("true_front", "front", not notes, value, {"skew": LIMITS.front_skew, "eyeRatio": LIMITS.front_eye_ratio, "flipDistance": LIMITS.mirrored_half}, "; ".join(notes))


def scale(pack: Pack) -> list[Check]:
    front = pack.views.get("front")
    checks = []
    if front is None or front.face is None:
        return [Check("scale", "front", False, None, LIMITS.scale_drift, "no front view to compare")]
    for name, view in pack.views.items():
        if name == "front":
            continue
        if view.face is None:
            checks.append(Check("scale", name, False, None, LIMITS.scale_drift, "no face"))
            continue
        size = view.face.height / front.face.height * front.size[1] / view.size[1]
        line = view.face.eye_line / view.size[1] - front.face.eye_line / front.size[1]
        notes = []
        if abs(size - 1) > LIMITS.scale_drift:
            notes.append(f"face is {size:.2f}x the front")
        if abs(line) > LIMITS.eye_line_drift:
            notes.append(f"eye line moves {line * front.size[1]:+.0f}px")
        checks.append(Check("scale", name, not notes, [_round(size), _round(line)], [LIMITS.scale_drift, LIMITS.eye_line_drift], "; ".join(notes)))
    return checks


def skin(pack: Pack) -> list[Check]:
    tones = {name: skin_tone(view) for name, view in pack.views.items()}
    base = tones.get("front")
    checks = []
    for name, tone in tones.items():
        if name == "front" or tone is None or base is None:
            continue
        delta = float(np.linalg.norm(tone - base))
        checks.append(Check("skin", name, delta <= LIMITS.skin_delta_e, _round(delta), LIMITS.skin_delta_e, "" if delta <= LIMITS.skin_delta_e else "skin tone changes with the turn"))
    return checks


PER_VIEW = (
    completeness, anchors, mouth_anchor, mouth_inside, mouth_halo, mouth_lip, single_mouth,
    mouth_open, mouth_range, erased_mouth, brows, eyes, cutout,
)


def _same_pixels(left: Sprite | None, right: Sprite | None) -> bool:
    if left is None or right is None:
        return False
    a, b = np.asarray(left.image), np.asarray(right.image)
    return a.shape == b.shape and bool(np.array_equal(a, b))


def _heads_mirrored(left: View, right: View) -> bool:
    a, b = left.head_canvas, right.head_canvas
    if a.shape != b.shape:
        return False
    flipped = a[:, ::-1]
    inked = (flipped[..., 3] >= INK) | (b[..., 3] >= INK)
    if int(inked.sum()) < 200:
        return False
    delta = np.abs(flipped.astype(np.int16) - b.astype(np.int16)).mean(axis=2)
    return float(delta[inked].mean()) <= 12.0


def mirrored_mouths(pack: Pack) -> Check | None:
    """Mirrored three-quarter heads cannot share the same mouth files."""
    left, right = pack.views.get("left"), pack.views.get("right")
    if left is None or right is None or not _heads_mirrored(left, right):
        return None
    same = [code for code in contract.MOUTHS if _same_pixels(left.mouth(code), right.mouth(code))]
    return Check(
        "anchors", "left/right", not same, len(same), 0,
        "" if not same else "left and right mouths are identical on mirrored heads: " + ", ".join(same),
        [f"mouth:{code}" for code in same],
    )


def side_mouths(pack: Pack) -> Check:
    """Three-quarter mouths copied from the front are not a drawn turn."""
    bad = []
    front = pack.views.get("front")
    for name in ("left", "right"):
        view = pack.views.get(name)
        if view is None:
            continue
        flagged = bool((view.document.get("mouthQA") or {}).get("frontDerived"))
        copied = bool(front and all(
            _same_pixels(front.mouth(code), view.mouth(code))
            for code in contract.VISEMES
            if front.mouth(code) is not None and view.mouth(code) is not None
        ) and any(view.mouth(code) is not None for code in contract.VISEMES))
        if flagged or copied:
            bad.append(name)
    return Check(
        "side_mouths", "pack", not bad, len(bad), 0,
        "" if not bad else "three-quarter mouths are the front set: " + ", ".join(bad),
    )


def body(view: View) -> Check:
    """A stand-in torso or a 2px neck is not a body."""
    provisional = bool((view.document.get("body") or {}).get("provisional"))
    neck = view.layer("neck")
    stub = neck is not None and neck.image.width <= 2 and neck.image.height <= 2
    passed = not provisional and not stub
    note = ""
    if provisional:
        note = "provisional torso"
    elif stub:
        note = "neck is a stub"
    return Check("body", view.name, passed, provisional or stub, False, note)


def required_views(pack: Pack) -> tuple[str, ...]:
    """Profile stays required unless the pack marks it optional."""
    if pack.profile_optional:
        return tuple(name for name in contract.REQUIRED_VIEWS if name != "profile")
    return contract.REQUIRED_VIEWS


def views_complete(pack: Pack) -> Check:
    """The 112-cell matrix needs front, both three-quarters and the profile."""
    needed = required_views(pack)
    missing_views = [name for name in needed if name not in pack.views]
    return Check(
        "views_complete", "pack", not missing_views, len(needed) - len(missing_views),
        len(needed), "" if not missing_views else "missing " + ", ".join(missing_views),
    )


def _mouth_mask(view: View) -> np.ndarray:
    """Small mask around the seated mouth. The head may change only inside it."""
    mask = np.zeros(view.head_canvas.shape[:2], bool)
    face = view.face
    if face is None or face.mouth is None:
        return mask
    unit = face.height
    mx, my = face.mouth
    half_x, half_y = 0.22 * unit, 0.10 * unit
    x0, x1 = max(0, int(mx - half_x)), min(mask.shape[1], int(mx + half_x))
    y0, y1 = max(0, int(my - half_y)), min(mask.shape[0], int(my + 0.14 * unit))
    mask[y0:y1, x0:x1] = True
    for _mark, _key, sprite in _mouths(view):
        drawn = sprite.mask(view.size, 16)
        mask |= cv2.dilate(drawn.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    mask &= ~mustache_mask(view)
    return mask


def _click_mask(view: View) -> np.ndarray:
    """Eyes and brows that the one-click cut is allowed to move. The rest of the head stays."""
    mask = np.zeros((view.size[1], view.size[0]), bool)
    for name in ("eye_socket", "eyes", "brow_left", "brow_right", "eyes_half", "eyes_closed"):
        layer = view.layer(name)
        if layer is None:
            continue
        drawn = layer.mask(view.size, 16)
        mask |= cv2.dilate(drawn.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    return mask


def eye_symmetry(view: View) -> Check:
    """Front eyes match in height and sit on one line. A turned view keeps both eyes."""
    face = view.face
    if face is None or len(face.eyes) < 2:
        if view.name == "profile":
            return Check("eye_symmetry", view.name, True, None, None, "profile keeps one eye")
        return Check("eye_symmetry", view.name, False, None, None, "two eyes missing")
    left, right = face.eyes[0], face.eyes[1]
    left_h, right_h = max(1, left[3] - left[1]), max(1, right[3] - right[1])
    ratio = min(left_h, right_h) / max(left_h, right_h)
    dy = abs(((left[1] + left[3]) / 2) - ((right[1] + right[3]) / 2))
    limit = 0.06 * face.height
    notes = []
    if view.name == "front" and ratio < 0.72:
        notes.append(f"eye heights differ ({ratio:.2f})")
    if dy > limit:
        notes.append(f"eye line differs by {dy:.0f}px")
    return Check("eye_symmetry", view.name, not notes, [_round(ratio), _round(dy)], _round(limit), "; ".join(notes))


def pupil_inside(view: View) -> Check:
    """Each iris stays inside its socket."""
    iris, socket = view.layer("iris"), view.layer("eye_socket") or view.layer("eyes")
    if iris is None or socket is None:
        return Check("pupil_inside", view.name, False, None, None, "no iris or socket")
    pupil = iris.mask(view.size)
    opening = socket.mask(view.size)
    if not pupil.any():
        return Check("pupil_inside", view.name, False, 0, 0, "iris is empty")
    outside = float((pupil & ~cv2.dilate(opening.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)).sum()) / int(pupil.sum())
    return Check(
        "pupil_inside", view.name, outside <= 0.08, _round(outside), 0.08,
        "" if outside <= 0.08 else f"iris leaves the socket ({outside:.2f})",
    )


def brow_present(view: View) -> Check:
    """Both brows are drawn, or the one profile brow."""
    wanted = ("brow_right",) if view.name == "profile" else contract.BROW_LAYERS
    missing_brows = []
    for name in wanted:
        layer = view.layer(name)
        if layer is None or not layer.mask(view.size, 40).any():
            missing_brows.append(name)
    if view.name == "profile" and missing_brows and any(
        view.layer(name) is not None and view.layer(name).mask(view.size, 40).any() for name in contract.BROW_LAYERS
    ):
        missing_brows = []
    return Check(
        "brow_present", view.name, not missing_brows, len(wanted) - len(missing_brows), len(wanted),
        "" if not missing_brows else "missing " + ", ".join(missing_brows),
    )


def head_preserved(view: View, original: View | None) -> Check:
    """Outside a small mouth mask, the head stays the original pixels. A changed moustache fails."""
    if original is None:
        return Check("head_preserved", view.name, True, None, 0, "no original to compare")
    before, after = original.head_canvas, view.head_canvas
    if before.shape != after.shape:
        return Check("head_preserved", view.name, False, None, 0, "head size changed")
    changed = np.any(before != after, axis=2)
    allowed = _mouth_mask(view)
    if (view.document or {}).get("clickCut"):
        allowed |= _click_mask(view)
    # A pasted plate is restored across the face skin. Hair stays. A blurred mouth stays in the mouth box.
    if original.face is not None and not seam_detect(original).passed:
        face = original.face
        skin = skin_mask(original) | skin_mask(view)
        allowed |= cv2.dilate(skin.astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool)
        jaw = np.zeros(before.shape[:2], bool)
        jaw[
            max(0, int(face.chin - 0.08 * face.height)):min(jaw.shape[0], int(face.chin + 0.30 * face.height)),
            max(0, int(face.eye_mid - 0.46 * face.height)):min(jaw.shape[1], int(face.eye_mid + 0.46 * face.height)),
        ] = True
        allowed |= jaw
        # The jaw feather sits just under the chin, on the edge of the head.
        allowed[
            max(0, int(face.chin - 0.20 * face.height)):min(allowed.shape[0], int(face.chin + 0.34 * face.height)),
            max(0, int(face.eye_mid - 1.35 * face.height)):min(allowed.shape[1], int(face.eye_mid + 1.35 * face.height)),
        ] = True
    # A brow cut is repaired on the forehead. The eyes and the hair stay.
    if original.face is not None and not brows(original).passed:
        face = original.face
        allowed[
            max(0, int(face.eye_line - 0.40 * face.height)):min(allowed.shape[0], int(face.eye_line - 0.01 * face.height)),
            max(0, int(face.eye_mid - 0.70 * face.height)):min(allowed.shape[1], int(face.eye_mid + 0.70 * face.height)),
        ] = True
    # Grain and a leftover-line erase stay around the mouth, including under a moustache.
    for source in (view, original):
        face = None if source is None else source.face
        if face is None or face.mouth is None:
            continue
        mx, my = face.mouth
        unit = face.height
        allowed[
            max(0, int(my - 0.22 * unit)):min(allowed.shape[0], int(my + 0.24 * unit)),
            max(0, int(mx - 0.32 * unit)):min(allowed.shape[1], int(mx + 0.32 * unit)),
        ] = True
    outside = changed & ~allowed
    count = int(outside.sum())
    return Check(
        "head_preserved", view.name, count == 0, count, 0,
        "" if count == 0 else f"{count} head pixels changed outside the mouth",
    )


def inpaint_artifact(view: View, original: View | None) -> Check:
    """The touched head must not show directional stripes or a straight seam."""
    if original is None:
        return Check("inpaint_artifact", view.name, True, None, None, "no original to compare")
    before, after = original.head_canvas, view.head_canvas
    if before.shape != after.shape:
        return Check("inpaint_artifact", view.name, False, None, None, "head size changed")
    changed = np.any(before != after, axis=2)
    # Restoring the source plate copies the drawing. Its own strokes are not an inpaint smear.
    # Once the seams and the mouth blur are gone, only the mouth touch-up is scored.
    if (
        original.face is not None
        and (not seam_detect(original).passed or not blur_patch(original).passed)
        and seam_detect(view).passed
        and blur_patch(view).passed
    ):
        changed &= _mouth_mask(view) | _mouth_mask(original)
    if int(changed.sum()) < 30:
        return Check("inpaint_artifact", view.name, True, 0, LIMITS.inpaint_stripe, "")
    def _marks(image: np.ndarray) -> tuple[float, float]:
        gray = cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        jxx = cv2.GaussianBlur(gx * gx, (0, 0), 1.0)
        jyy = cv2.GaussianBlur(gy * gy, (0, 0), 1.0)
        jxy = cv2.GaussianBlur(gx * gy, (0, 0), 1.0)
        trace = jxx + jyy
        disc = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4 * jxy * jxy, 0))
        lead, trail = (trace + disc) / 2, (trace - disc) / 2
        coher = (lead - trail) / np.maximum(lead + trail, 1e-3)
        strong = changed & (lead > 30)
        stripe = float(coher[strong].mean()) if strong.any() else 0.0
        seam = 0.0
        for y in np.nonzero(changed.any(1))[0]:
            xs = np.nonzero(changed[y])[0]
            if xs.size >= 20:
                seam = max(seam, float(np.abs(gy[y, xs]).mean()))
        for x in np.nonzero(changed.any(0))[0]:
            ys = np.nonzero(changed[:, x])[0]
            if ys.size >= 20:
                seam = max(seam, float(np.abs(gx[ys, x]).mean()))
        return stripe, seam

    stripe, seam = _marks(after)
    _was_stripe, was_seam = _marks(before)
    notes = []
    # A few dozen cleaned pixels follow the lip shade. A smear covers a wider patch.
    if stripe > LIMITS.inpaint_stripe and int(changed.sum()) >= 200:
        notes.append(f"directional stripes {stripe:.2f}")
    # A removed crease leaves the lip shade, whose own edge can sit above the
    # limit. That seam fails only when the edit did not weaken the original edge.
    if seam > LIMITS.inpaint_seam and seam >= was_seam:
        notes.append(f"straight seam {seam:.0f}")
    return Check(
        "inpaint_artifact", view.name, not notes, [_round(stripe), _round(seam)],
        [LIMITS.inpaint_stripe, LIMITS.inpaint_seam], "; ".join(notes),
    )


def _head_mouth_line(view: View) -> float | None:
    """Centre of a mouth line still painted on the head, or None."""
    face = view.face
    if face is None or face.mouth is None:
        return None
    head = view.head_canvas
    unit = face.height
    mx, my = face.mouth
    y0, y1 = max(1, int(my - 0.14 * unit)), min(head.shape[0] - 1, int(my + 0.10 * unit))
    x0, x1 = max(0, int(mx - 0.16 * unit)), min(head.shape[1], int(mx + 0.16 * unit))
    cover = cv2.dilate(mustache_mask(view).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    light = cv2.cvtColor(head[..., :3], cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    rows = []
    for y in range(y0, y1):
        vis = (head[y, x0:x1, 3] >= 250) & ~cover[y, x0:x1]
        if int(vis.sum()) < 8:
            continue
        row = light[y, x0:x1]
        neigh = float(np.median(np.concatenate([light[y - 4, x0:x1][vis], light[y + 4, x0:x1][vis]])))
        dark = vis & (row < neigh - 18) & (row < 175)
        if int(dark.sum()) >= 10:
            rows.append(y)
    if len(rows) < 2:
        return None
    return float(np.median(rows))


def double_mouth(view: View) -> Check:
    """One mouth stroke on the face. A crease left above the seated sprite fails."""
    face = view.face
    if face is None or face.mouth is None:
        return Check("double_mouth", view.name, False, None, 1, "no mouth seat")
    from .compose import Compositor  # noqa: PLC0415

    canvas = np.asarray(Compositor(view).cell("X", lid="open", expression="neutral"))
    unit = face.height
    mx, my = face.mouth
    edge = mustache_edge(view)
    y0 = int(edge + 1) if edge is not None else int(my - 0.12 * unit)
    # Look past the sprite. A painted line left on the chin is a second mouth.
    y1 = int(min(face.chin - 0.20 * unit, my + 0.14 * unit))
    x0, x1 = max(0, int(mx - 0.16 * unit)), min(canvas.shape[1], int(mx + 0.16 * unit))
    cover = mustache_mask(view)
    light = cv2.cvtColor(canvas[..., :3], cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    rows = []
    for y in range(max(0, y0), min(canvas.shape[0], max(y0 + 1, y1))):
        vis = (canvas[y, x0:x1, 3] >= 128) & ~cover[y, x0:x1]
        if int(vis.sum()) < 8:
            continue
        row = light[y, x0:x1][vis]
        # A real mouth stroke is dark. A soft lip shadow stays lighter than this.
        if int((row < 145).sum()) >= 12 and float(row.min()) < 120:
            rows.append(y)
    bands = 0
    prev = None
    for y in rows:
        if prev is None or y > prev + 1:
            bands += 1
        prev = y
    passed = bands <= 1
    return Check(
        "double_mouth", view.name, passed, bands, 1,
        "" if passed else "two mouth lines",
    )


def seam_detect(view: View) -> Check:
    """Straight colour or luminance steps along face rows and columns.

    A pasted plate, a cut brow, or a hard layer edge leaves a long step. A drawn
    wrinkle is short and does not run straight across the face. A brow shade
    changes over several rows, so the short step stays small.
    """
    face = view.face
    if face is None:
        return Check("seam_detect", view.name, False, None, None, "no face")
    head = view.head_canvas
    light = cv2.cvtColor(head[..., :3], cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    # The face outline is a real edge. Only opaque interior skin can hide a pasted seam.
    opaque = head[..., 3] >= 250
    skin = cv2.erode((skin_mask(view) & opaque).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    # A moustache edge and a mouth line are drawn strokes, not a pasted plate.
    # Copy: the cached mask must stay the moustache, or the seat walks down the face.
    ignore = mustache_mask(view).copy()
    found = _mouth_zone(view)
    if found is not None:
        zone, (zx0, zy0, zx1, zy1) = found
        ignore[zy0:zy1, zx0:zx1] |= zone
    ignore = cv2.dilate(ignore.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    edge = mustache_edge(view)
    unit = face.height
    if edge is not None:
        ignore[max(0, int(edge - 6)):min(ignore.shape[0], int(edge + 0.10 * unit))] = True
    skin &= ~ignore
    skin_dist = cv2.distanceTransform(skin.astype(np.uint8), cv2.DIST_L2, 5)
    y0 = max(4, int(face.eye_line - 0.42 * unit))
    # The chin shade is a drawn contour. A pasted cut is caught by the alpha drop below.
    y1 = min(light.shape[0] - 4, int(face.chin - 0.10 * unit))
    x0 = max(4, int(face.eye_mid - 0.42 * unit))
    x1 = min(light.shape[1] - 4, int(face.eye_mid + 0.42 * unit))
    # A vertical paste edge sits inside the face. The cheek shadow and the hair sit farther out.
    col0 = max(x0, int(face.eye_mid - 0.32 * unit))
    col1 = min(x1, int(face.eye_mid + 0.32 * unit))
    span = max(16, int(LIMITS.seam_span * unit))
    worst = 0.0
    hits = []
    gap = 4
    for y in range(y0, y1):
        step = np.abs(light[y + gap, x0:x1] - light[y - gap, x0:x1])
        jump = _peak_jump(light, y, x0, x1, gap, axis=0)
        live = skin[y, x0:x1] & opaque[y - gap, x0:x1] & opaque[y + gap, x0:x1]
        live &= _flat_sides(light, y, x0, x1, gap, axis=0)
        flagged = live & (step >= LIMITS.seam_step) & (jump >= LIMITS.seam_short)
        run = _long_run(flagged)
        # A shade changes on part of the row. A pasted edge steps across the live skin.
        wide = int(live.sum()) >= span and int(flagged.sum()) >= 0.55 * int(live.sum())
        if run >= span and wide and float(np.median(step[live])) >= LIMITS.seam_step:
            worst = max(worst, float(np.median(step[live])))
            hits.append(f"row {y}")
    for x in range(col0, col1):
        step = np.abs(light[y0:y1, x + gap] - light[y0:y1, x - gap])
        jump = _peak_jump(light, x, y0, y1, gap, axis=1)
        live = skin[y0:y1, x] & opaque[y0:y1, x - gap] & opaque[y0:y1, x + gap]
        live &= _flat_sides(light, x, y0, y1, gap, axis=1)
        # Hair and the cheek shadow sit on the skin edge. A pasted border is inside the face.
        live &= skin_dist[y0:y1, x] >= 0.14 * unit
        flagged = live & (step >= LIMITS.seam_step) & (jump >= LIMITS.seam_short)
        run = _long_run(flagged)
        wide = int(live.sum()) >= span and int(flagged.sum()) >= 0.55 * int(live.sum())
        if run >= span and wide and float(np.median(step[live])) >= LIMITS.seam_step:
            worst = max(worst, float(np.median(step[live])))
            hits.append(f"col {x}")
    # A head cut on a straight horizontal line leaves a long alpha drop across the chin.
    # A drawn jaw curves, so its drop covers only a short run on any one row.
    alpha = head[..., 3]
    chin0 = max(1, int(face.chin - 0.12 * unit))
    chin1 = min(alpha.shape[0] - 1, int(face.chin + 0.08 * unit))
    chin_span = max(span, int(0.28 * unit))
    for y in range(chin0, chin1):
        drop = (alpha[y - 1, x0:x1] >= 200) & (alpha[y, x0:x1] < 40)
        run = _long_run(drop)
        if run >= chin_span:
            hits.append(f"chin row {y}")
            worst = max(worst, float(run))
    note = "" if not hits else "straight seam on " + ", ".join(hits[:6])
    return Check("seam_detect", view.name, not hits, _round(worst), LIMITS.seam_step, note)


def _peak_jump(light: np.ndarray, fixed: int, a0: int, a1: int, gap: int, axis: int) -> np.ndarray:
    """Largest step between neighbouring rows or columns inside the seam gap.

    A shade spends the change across the gap. A pasted edge spends it on one step.
    """
    if axis == 0:
        band = light[fixed - gap:fixed + gap + 1, a0:a1]
        if band.shape[0] < 2:
            return np.zeros(a1 - a0, np.float32)
        return np.abs(np.diff(band, axis=0)).max(axis=0)
    band = light[a0:a1, fixed - gap:fixed + gap + 1]
    if band.shape[1] < 2:
        return np.zeros(a1 - a0, np.float32)
    return np.abs(np.diff(band, axis=1)).max(axis=1)


def _flat_sides(light: np.ndarray, fixed: int, a0: int, a1: int, gap: int, axis: int) -> np.ndarray:
    """True where both sides of a step are flat skin. A nose shade is a slope, not a seam."""
    if axis == 0:
        before = light[fixed - gap - 2:fixed - gap, a0:a1]
        after = light[fixed + gap:fixed + gap + 2, a0:a1]
        if before.shape[0] < 2 or after.shape[0] < 2:
            return np.zeros(a1 - a0, bool)
        return (before.std(axis=0) < 8.0) & (after.std(axis=0) < 8.0)
    before = light[a0:a1, fixed - gap - 2:fixed - gap]
    after = light[a0:a1, fixed + gap:fixed + gap + 2]
    if before.shape[1] < 2 or after.shape[1] < 2:
        return np.zeros(a1 - a0, bool)
    return (before.std(axis=1) < 8.0) & (after.std(axis=1) < 8.0)


def _long_run(flags: np.ndarray) -> int:
    """Longest run. A gap of up to 3 pixels still belongs to the same straight seam."""
    best = run = gap = 0
    for flag in flags.tolist():
        if flag:
            run += gap + 1
            gap = 0
            best = max(best, run)
        elif run:
            gap += 1
            if gap > 3:
                run = gap = 0
        else:
            gap = 0
    return best


def blur_patch(view: View) -> Check:
    """Mouth skin stays as sharp as the cheek beside it. A blurred fill fails."""
    face = view.face
    if face is None or face.mouth is None:
        return Check("blur_patch", view.name, False, None, None, "no mouth")
    head = view.head_canvas
    light = cv2.cvtColor(head[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(light, cv2.CV_32F)
    unit = face.height
    mx, my = face.mouth
    skin = skin_mask(view) & (head[..., 3] >= 250)
    mouth = np.zeros(light.shape, bool)
    mouth[max(0, int(my - 0.08 * unit)):int(my + 0.10 * unit), max(0, int(mx - 0.16 * unit)):int(mx + 0.16 * unit)] = True
    mouth &= skin
    cheek = np.zeros(light.shape, bool)
    cheek[max(0, int(my - 0.06 * unit)):int(my + 0.12 * unit), max(0, int(mx - 0.38 * unit)):int(mx - 0.20 * unit)] = True
    cheek[max(0, int(my - 0.06 * unit)):int(my + 0.12 * unit), max(0, int(mx + 0.20 * unit)):int(mx + 0.38 * unit)] = True
    cheek &= skin
    # Drawn cheek lines are sharper than skin. Compare the skin, not the ink.
    lab = cv2.cvtColor(head[..., :3], cv2.COLOR_RGB2LAB)[..., 0]
    if mouth.any():
        mouth &= lab >= float(np.median(lab[mouth])) - 16
    if cheek.any():
        cheek &= lab >= float(np.median(lab[cheek])) - 16
    if int(mouth.sum()) < 30 or int(cheek.sum()) < 30:
        return Check("blur_patch", view.name, True, None, LIMITS.blur_ratio, "mouth skin too small to score")
    sharp_m = float(lap[mouth].var())
    sharp_c = float(lap[cheek].var())
    ratio = sharp_m / max(sharp_c, 1e-3)
    return Check(
        "blur_patch", view.name, ratio >= LIMITS.blur_ratio, _round(ratio), LIMITS.blur_ratio,
        "" if ratio >= LIMITS.blur_ratio else f"mouth skin is blurred ({ratio:.2f} of the cheek)",
    )


def mouth_shape(sprite: Sprite | None) -> dict[str, float] | None:
    """Curve, opening and teeth of one mouth sprite.

    Curve is positive when the corners sit below the centre (a frown) and
    negative when they sit above the centre (a smile). The unit is mouth widths.
    """
    if sprite is None or not sprite.drawn:
        return None
    image = np.asarray(sprite.image.convert("RGBA"))
    ink = image[..., 3] >= 16
    if int(ink.sum()) < 6:
        return None
    ys, xs = np.nonzero(ink)
    x0, x1 = int(xs.min()), int(xs.max())
    width = max(1, x1 - x0)
    def centre_y(frac: float) -> float | None:
        x = int(round(x0 + frac * width))
        column = ink[:, max(0, x - 1):min(ink.shape[1], x + 2)]
        found = np.nonzero(column)[0]
        return None if found.size == 0 else float(found.mean())
    left, mid, right = centre_y(0.08), centre_y(0.50), centre_y(0.92)
    if left is None or mid is None or right is None:
        return None
    rgb = image[..., :3].astype(np.int16)
    teeth = float((ink & (rgb.min(axis=2) > 150)).sum() / max(1, int(ink.sum())))
    return {
        "curve": ((left + right) / 2.0 - mid) / width,
        "tilt": (right - left) / width,
        "opening": (int(ys.max()) - int(ys.min()) + 1) / width,
        "teeth": teeth,
        "width": float(width),
    }


def shape_fault(name: str, shape: dict[str, float] | None, view: str = "front") -> str:
    """Why this mouth does not match the contract table. Empty when it matches."""
    spec = contract.MOUTH_SHAPES.get(name)
    if spec is None:
        return "expression is not in the mouth table"
    if shape is None:
        # A profile stroke can be too thin to read corners. A missing sprite still fails above.
        return "" if view == "profile" else "mouth shape cannot be measured"
    curve, opening, teeth = shape["curve"], shape["opening"], shape["teeth"]
    tilt = float(shape.get("tilt") or 0.0)
    # A profile mouth is a short side line. Corners and teeth often do not show.
    profile = view == "profile"
    notes = []
    if not profile and spec.curve == "down" and curve < 0.035:
        notes.append("corners are not below the centre")
    elif not profile and spec.curve == "up" and curve > -0.030:
        notes.append("corners are not above the centre")
    elif not profile and spec.curve == "flat" and (abs(curve) > 0.045 or abs(tilt) > 0.040):
        notes.append("line is not straight")
    elif not profile and spec.curve == "crooked" and (abs(tilt) < 0.035 or abs(curve) > 0.080):
        notes.append("line is not a slight tilt")
    elif profile and spec.curve == "down" and curve < -0.060:
        notes.append("corners are not below the centre")
    elif profile and spec.curve == "up" and curve > 0.060:
        notes.append("corners are not above the centre")
    if spec.opening == "closed" and opening > 0.42 and not profile:
        notes.append("mouth is open")
    elif spec.opening == "open" and opening < 0.28:
        notes.append("mouth is not open")
    elif spec.opening == "round" and opening < 0.70:
        notes.append("mouth is not an open O")
    if not profile and spec.teeth == "none" and teeth > 0.06:
        notes.append("teeth show")
    elif not profile and spec.teeth in {"show", "clenched"} and teeth < 0.06:
        notes.append("teeth are missing")
    if spec.teeth == "clenched" and curve < -0.070:
        notes.append("clenched mouth reads as a smile")
    return "; ".join(notes)


def emotion_semantic(view: View) -> Check:
    """Each expression mouth matches the contract table: curve, opening and teeth."""
    notes = []
    marks = []
    checked = 0
    for name in contract.EXPRESSION_ORDER:
        sprite = view.expressions.get(name)
        if sprite is None or not sprite.drawn:
            continue
        checked += 1
        fault = shape_fault(name, mouth_shape(sprite), view.name)
        if fault:
            marks.append(f"expression:{name}")
            notes.append(f"{name}: {fault}")
    if checked == 0:
        return Check("emotion_semantic", view.name, False, 0, len(contract.EXPRESSION_ORDER), "no expression mouths")
    return Check(
        "emotion_semantic", view.name, not notes, checked, len(contract.EXPRESSION_ORDER),
        "" if not notes else "; ".join(notes), marks,
    )


def sprite_aliasing(view: View) -> Check:
    """A mouth edge keeps partial alpha. A hard jump from clear to opaque fails."""
    worst = 0.0
    marks = []
    seen = set()
    for mark, key, sprite in _mouths(view):
        if key == "rest" and mark.startswith("expression:"):
            continue
        if mark in seen:
            continue
        seen.add(mark)
        alpha = sprite.array[..., 3]
        if alpha.size == 0 or int((alpha >= 16).sum()) < 8:
            continue
        if sprite.box is not None and sprite.box[3] - sprite.box[1] <= 3:
            continue
        opaque = alpha >= 240
        clear = alpha <= 20
        touch = np.zeros_like(clear)
        touch[1:] |= clear[:-1]
        touch[:-1] |= clear[1:]
        touch[:, 1:] |= clear[:, :-1]
        touch[:, :-1] |= clear[:, 1:]
        hard = int((opaque & touch).sum())
        soft = int(((alpha > 20) & (alpha < 240)).sum())
        share = hard / max(1, hard + soft)
        worst = max(worst, share)
        if share > LIMITS.sprite_alias:
            marks.append(mark)
    return Check(
        "sprite_aliasing", view.name, not marks, _round(worst), LIMITS.sprite_alias,
        "" if not marks else "hard mouth edge: " + ", ".join(marks), marks,
    )


def run(pack: Pack, reference: Pack | None = None, source: Pack | None = None) -> list[Check]:
    checks: list[Check] = [views_complete(pack)]
    for name in required_views(pack):
        if name not in pack.views:
            checks.append(Check("completeness", name, False, None, None, "view missing"))
    for view in pack.views.values():
        if view.face is None:
            checks.append(completeness(view))
            continue
        checks += [gate(view) for gate in PER_VIEW]
        checks += [eye_symmetry(view), pupil_inside(view), brow_present(view)]
        checks.append(double_mouth(view))
        checks.append(sprite_aliasing(view))
        checks.append(seam_detect(view))
        checks.append(blur_patch(view))
        checks.append(emotion_semantic(view))
        if source is not None and view.name in source.views:
            checks.append(head_preserved(view, source.views[view.name]))
            checks.append(inpaint_artifact(view, source.views[view.name]))
        checks.append(body(view))
    checks.append(true_front(pack))
    checks.append(side_mouths(pack))
    checks += mouth_style(pack)
    checks += jaw_edge(pack, reference)
    pair = mirrored_mouths(pack)
    if pair is not None:
        checks.append(pair)
    checks += scale(pack) + skin(pack)
    return checks
