"""Devil gates that the shared matrix does not already score.

Shared gates still run through ``products.animind_core.matrix.gates``. These checks
cover emotion shape, seams, blur, inpaint, head preservation, eye symmetry,
pupils, brows, and the three required views.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from products.animind_core.matrix import contract
from products.animind_core.matrix.compose import Compositor
from products.animind_core.matrix.gates import Check, skin_mask
from products.animind_core.matrix.pack import INK, Pack, Sprite, View

EXTRA_GATES = (
    "emotion_semantic",
    "seam_detect",
    "blur_patch",
    "inpaint_artifact",
    "head_preserved",
    "eye_symmetry",
    "pupil_inside",
    "brow_present",
    "views_complete",
)
NEEDED_VIEWS = ("front", "left", "right")


def _round(value: float) -> float:
    return round(float(value), 4)


def _ink_box(sprite: Sprite) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    if sprite is None or not sprite.drawn or sprite.box is None:
        return None
    arr = sprite.array
    drawn = arr[..., 3] >= INK
    return arr, sprite.box


def _points(sprite: Sprite, tilt: float) -> tuple[np.ndarray, np.ndarray] | None:
    found = _ink_box(sprite)
    if found is None:
        return None
    arr, box = found
    drawn = arr[..., 3] >= INK
    ys, xs = np.nonzero(drawn)
    if xs.size < 8:
        return None
    # Score the mouth in its own axis. A three-quarter mouth is turned with the face.
    cx = (box[0] + box[2]) / 2 - sprite.x
    cy = (box[1] + box[3]) / 2 - sprite.y
    rad = np.radians(-tilt)
    dx, dy = xs - cx, ys - cy
    rx = dx * np.cos(rad) - dy * np.sin(rad)
    ry = dx * np.sin(rad) + dy * np.cos(rad)
    return rx, ry


def _corner_delta(sprite: Sprite, tilt: float = 0.0) -> float | None:
    """Positive when the corners sit below the middle (a frown)."""
    found = _points(sprite, tilt)
    if found is None:
        return None
    xs, ys = found
    left = ys[xs <= np.percentile(xs, 18)]
    right = ys[xs >= np.percentile(xs, 82)]
    mid = ys[(xs >= np.percentile(xs, 40)) & (xs <= np.percentile(xs, 60))]
    if left.size == 0 or right.size == 0 or mid.size == 0:
        return None
    centre = float(np.median(mid))
    left_drop = float(np.median(left) - centre)
    right_drop = float(np.median(right) - centre)
    # A slash drops one end only. Both ends have to move the same way.
    if left_drop >= 0 and right_drop >= 0:
        return min(left_drop, right_drop)
    if left_drop <= 0 and right_drop <= 0:
        return max(left_drop, right_drop)
    return 0.0


def _cavity_share(sprite: Sprite) -> float | None:
    """Share of mouth ink that is the dark inside of an open O."""
    found = _ink_box(sprite)
    if found is None:
        return None
    arr, _box = found
    drawn = arr[..., 3] >= INK
    if int(drawn.sum()) < 8:
        return None
    rgb = arr[..., :3].astype(np.int16)
    dark = drawn & (rgb.max(axis=2) < 55)
    return float(dark.sum()) / float(drawn.sum())


def _aspect(sprite: Sprite, tilt: float = 0.0) -> float | None:
    found = _points(sprite, tilt)
    if found is None:
        return None
    xs, ys = found
    width = max(1.0, float(xs.max() - xs.min()))
    height = float(ys.max() - ys.min())
    return height / width


def emotion_semantic(view: View) -> Check:
    notes, marks = [], []
    rules = {
        "sad": lambda d, a: d is not None and d > 0.6,
        "smile": lambda d, a: d is not None and d < -0.4,
        "happy": lambda d, a: d is not None and d < -0.4,
        "smug_smile": lambda d, a: d is not None and d < -0.2,
        "surprised": lambda d, a: a is not None and a >= 0.42,
        "angry": lambda d, a: d is not None and d > 0.2,
        "stressed_grimace": lambda d, a: a is not None and a < 0.55,
        "ironic": lambda d, a: d is not None,
        "thoughtful": lambda d, a: a is not None and a < 0.50,
        "neutral": lambda d, a: a is not None and a < 0.45,
    }
    measured: dict[str, Any] = {}
    from products.animind_core.matrix import gates as shared
    marks_face = shared.face_landmarks(view)
    tilt = 0.0 if marks_face is None else float(marks_face["tilt"])
    smile = view.mouth("smile")
    samples = [("smile", smile)]
    for name in contract.EXPRESSION_ORDER:
        samples.append((name, view.mouth(contract.expression(name).mouth)))
    surprised = view.mouth("surprised") or view.mouth("E")
    samples.append(("surprised_O", surprised))
    for name, sprite in samples:
        key = "surprised" if name == "surprised_O" else name
        delta = None if sprite is None else _corner_delta(sprite, tilt)
        aspect = None if sprite is None else _aspect(sprite, tilt)
        cavity = None if sprite is None else _cavity_share(sprite)
        measured[name] = {
            "corner": None if delta is None else _round(delta),
            "aspect": None if aspect is None else _round(aspect),
            "cavity": None if cavity is None else _round(cavity),
        }
        rule = rules.get(key)
        open_o = key != "surprised" or (cavity is not None and cavity >= 0.18)
        # The contract table is the emotion check. The corner rule stays for the smile cell.
        if key != "smile":
            fault = "missing" if sprite is None else shared.shape_fault(key, shared.mouth_shape(sprite), view.name)
            if fault:
                marks.append(f"expression:{key}")
                notes.append(f"{name} mouth shape does not match the emotion")
            continue
        if sprite is None or rule is None or not rule(delta, aspect) or not open_o:
            marks.append(f"expression:{key}" if key != "smile" else "mouth:smile")
            notes.append(f"{name} mouth shape does not match the emotion")
    return Check("emotion_semantic", view.name, not notes, measured, None, "; ".join(notes), marks)


def seam_detect(view: View) -> Check:
    """A hard vertical or horizontal cut across the face is a seam."""
    head = view.head_canvas
    face = view.face
    if face is None:
        return Check("seam_detect", view.name, False, None, None, "no face")
    y0, y1 = max(0, int(face.eye_line - 0.2 * face.height)), min(head.shape[0], int(face.chin))
    x0, x1 = max(0, int(face.eye_mid - 0.55 * face.height)), min(head.shape[1], int(face.eye_mid + 0.55 * face.height))
    patch = head[y0:y1, x0:x1]
    if patch.size == 0:
        return Check("seam_detect", view.name, False, None, None, "empty face")
    light = cv2.cvtColor(patch[..., :3], cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    opaque = patch[..., 3] >= 250
    col = np.abs(np.diff(light, axis=1)).mean(axis=0)
    row = np.abs(np.diff(light, axis=0)).mean(axis=1)
    col_hit = float((col > 18).mean()) if col.size else 0.0
    row_hit = float((row > 18).mean()) if row.size else 0.0
    # A drawn contour is local. A seam is a long straight jump.
    seam = max(col_hit, row_hit)
    passed = seam < 0.22 and int(opaque.sum()) > 80
    return Check("seam_detect", view.name, passed, _round(seam), 0.22, "" if passed else "straight seam across the face")


def blur_patch(view: View) -> Check:
    face = view.face
    if face is None or face.mouth is None:
        return Check("blur_patch", view.name, False, None, None, "no face")
    head = view.head_canvas
    unit = face.height
    mx, my = face.mouth
    y0, y1 = max(0, int(my - 0.18 * unit)), min(head.shape[0], int(my + 0.18 * unit))
    x0, x1 = max(0, int(mx - 0.28 * unit)), min(head.shape[1], int(mx + 0.28 * unit))
    patch = head[y0:y1, x0:x1]
    cheek = head[max(0, int(face.eye_line + 0.18 * unit)):int(face.eye_line + 0.38 * unit), x0:x1]
    if patch.size == 0 or cheek.size == 0:
        return Check("blur_patch", view.name, False, None, None, "no mouth neighbourhood")
    def sharp(rgb: np.ndarray, alpha: np.ndarray) -> float:
        grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        vals = cv2.Laplacian(grey, cv2.CV_32F)[alpha >= 250]
        return float(vals.var()) if vals.size else 0.0
    mouth_s = sharp(patch[..., :3], patch[..., 3])
    cheek_s = sharp(cheek[..., :3], cheek[..., 3])
    ratio = mouth_s / max(cheek_s, 1.0)
    passed = ratio >= 0.18
    return Check("blur_patch", view.name, passed, _round(ratio), 0.18, "" if passed else "mouth neighbourhood is blurred")


def inpaint_artifact(view: View) -> Check:
    """Filled brow or iris holes stay close to the surrounding skin or sclera."""
    face = view.face
    if face is None:
        return Check("inpaint_artifact", view.name, False, None, None, "no face")
    head = view.head_canvas
    notes = []
    worst = 0.0
    for box in face.eyes:
        x0, y0, x1, y1 = box
        pad = max(4, (y1 - y0) // 2)
        window = head[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
        if window.size == 0:
            continue
        lab = cv2.cvtColor(window[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
        opaque = window[..., 3] >= 250
        if int(opaque.sum()) < 20:
            continue
        med = np.median(lab[opaque], axis=0)
        dist = np.linalg.norm(lab - med, axis=2)
        specks = opaque & (dist > 48)
        share = float(specks.sum()) / max(1, int(opaque.sum()))
        worst = max(worst, share)
        if share > 0.42:
            notes.append("speckled fill around an eye")
    return Check("inpaint_artifact", view.name, not notes, _round(worst), 0.42, "; ".join(notes))


def head_preserved(view: View) -> Check:
    """Horns, hair and the jaw stay on the cut head."""
    head = view.layer("head")
    if head is None or view.face is None:
        return Check("head_preserved", view.name, False, None, None, "no head")
    canvas = view.head_canvas
    opaque = canvas[..., 3] >= INK
    top = np.nonzero(opaque.any(axis=1))[0]
    if top.size == 0:
        return Check("head_preserved", view.name, False, None, None, "empty head")
    crown = int(top[0])
    horn_band = opaque[crown:crown + max(8, int(0.18 * view.face.height))]
    horns = int(horn_band.sum())
    jaw = opaque[int(view.face.chin) - 4:int(view.face.chin) + 8]
    passed = horns > 80 and int(jaw.sum()) > 20 and canvas.shape[0] >= 1024
    note = "" if passed else "horns, jaw or master height missing"
    return Check("head_preserved", view.name, passed, {"horns": horns, "height": canvas.shape[0]}, {"height": 1024}, note)


def eye_symmetry(view: View) -> Check:
    face = view.face
    if face is None or len(face.eyes) < 2:
        return Check("eye_symmetry", view.name, view.name != "front", None, 0.80, "need two eyes")
    widths = [box[2] - box[0] for box in face.eyes]
    heights = [box[3] - box[1] for box in face.eyes]
    ratio = min(widths) / max(1, max(widths))
    hratio = min(heights) / max(1, max(heights))
    limit = 0.72 if view.name != "front" else 0.80
    passed = ratio >= limit and hratio >= 0.70
    return Check("eye_symmetry", view.name, passed, [_round(ratio), _round(hratio)], limit, "" if passed else "eyes differ in size")


def pupil_inside(view: View) -> Check:
    iris, socket = view.layer("iris"), view.layer("eye_socket")
    if iris is None or socket is None:
        return Check("pupil_inside", view.name, False, None, 0.02, "no iris or socket")
    pupil = iris.mask(view.size)
    opening = socket.mask(view.size)
    aside = float((pupil & ~opening).sum()) / max(1, int(pupil.sum()))
    passed = aside <= 0.08
    return Check("pupil_inside", view.name, passed, _round(aside), 0.08, "" if passed else "iris leaves the socket")


def brow_present(view: View) -> Check:
    missing = [side for side in ("left", "right") if view.layer(f"brow_{side}") is None]
    return Check(
        "brow_present", view.name, not missing, 2 - len(missing), 2,
        "" if not missing else "missing " + ", ".join(missing),
    )


def views_complete(pack: Pack) -> Check:
    missing = [name for name in NEEDED_VIEWS if name not in pack.views]
    return Check(
        "views_complete", "pack", not missing, len(NEEDED_VIEWS) - len(missing),
        len(NEEDED_VIEWS), "" if not missing else "missing " + ", ".join(missing),
    )


def run_extra(pack: Pack) -> list[Check]:
    checks = [views_complete(pack)]
    for view in pack.views.values():
        checks += [
            emotion_semantic(view), seam_detect(view), blur_patch(view), inpaint_artifact(view),
            head_preserved(view), eye_symmetry(view), pupil_inside(view), brow_present(view),
        ]
    return checks
