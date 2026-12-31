"""Snap landmarks onto the visible feature, then score the geometry."""
from __future__ import annotations

import cv2
import numpy as np

from .types import Brow, Eye, FaceLandmarks, Point


def _gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _eye_box(eye: Eye) -> tuple[int, int, int, int] | None:
    if len(eye.contour) < 3:
        return None
    xs = [p[0] for p in eye.contour]
    ys = [p[1] for p in eye.contour]
    return min(xs), min(ys), max(xs), max(ys)


def _replace(marks: FaceLandmarks, **changes) -> FaceLandmarks:
    payload = {
        "view": marks.view,
        "width": marks.width,
        "height": marks.height,
        "left_eye": marks.left_eye,
        "right_eye": marks.right_eye,
        "left_brow": marks.left_brow,
        "right_brow": marks.right_brow,
        "nose_tip": marks.nose_tip,
        "mouth_left": marks.mouth_left,
        "mouth_right": marks.mouth_right,
        "mouth_center": marks.mouth_center,
        "chin": marks.chin,
        "axis": marks.axis,
        "head_width": marks.head_width,
        "head_height": marks.head_height,
        "confidence": marks.confidence,
        "backend": marks.backend,
        "mouth_empty": marks.mouth_empty,
        "extras": marks.extras,
    }
    payload.update(changes)
    return FaceLandmarks(**payload)


def _eye_contour(cx: float, cy: float, rx: float, ry: float) -> tuple[tuple[int, int], ...]:
    pts = []
    for i in range(12):
        angle = 2.0 * np.pi * i / 12.0
        pts.append((int(round(cx + rx * np.cos(angle))), int(round(cy + ry * np.sin(angle)))))
    return tuple(pts)


def snap_blank_eye(rgb: np.ndarray, eye: Eye) -> Eye:
    """Blank charge eyes: the socket is the white sclera, and the pupil sits in its centre."""
    if not eye.visible:
        return eye
    gray = _gray(rgb)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    height, width = gray.shape
    box = _eye_box(eye)
    if box is None:
        half = max(16, int(0.04 * width))
        box = (
            int(eye.center.x - half),
            int(eye.center.y - half // 2),
            int(eye.center.x + half),
            int(eye.center.y + half // 2),
        )
    x0, y0, x1, y1 = box
    pad_x = max(8, (x1 - x0) // 2)
    pad_y = max(6, y1 - y0)
    xa, ya = max(0, x0 - pad_x), max(0, y0 - pad_y)
    xb, yb = min(width, x1 + pad_x + 1), min(height, y1 + pad_y + 1)
    crop_g = gray[ya:yb, xa:xb]
    crop_s = hsv[ya:yb, xa:xb, 1]
    if crop_g.size == 0:
        return eye
    white = (crop_g > 210) & (crop_s < 40)
    if int(white.sum()) < 16:
        return eye
    count, labels, stats, centres = cv2.connectedComponentsWithStats(white.astype(np.uint8), 8)
    best = None
    for index in range(1, count):
        area = int(stats[index][4])
        bw, bh = int(stats[index][2]), int(stats[index][3])
        if area < 40 or bw < 10 or bh < 6:
            continue
        aspect = bw / max(1, bh)
        if aspect < 0.8 or aspect > 3.8:
            continue
        cx = float(centres[index][0] + xa)
        cy = float(centres[index][1] + ya)
        if abs(cx - eye.center.x) > max(18.0, bw) or abs(cy - eye.center.y) > max(14.0, bh):
            continue
        # A drawn pupil is a dark blob inside the white. A charge eye stays blank.
        x0b, y0b = int(stats[index][0]), int(stats[index][1])
        patch = crop_g[y0b:y0b + bh, x0b:x0b + bw]
        if patch.size and int((patch < 80).sum()) > 4:
            continue
        if patch.size and float(np.median(patch[labels[y0b:y0b + bh, x0b:x0b + bw] == index])) < 215:
            continue
        dist = (cx - eye.center.x) ** 2 + (cy - eye.center.y) ** 2
        if best is None or dist < best[0]:
            best = (dist, cx, cy, bw, bh)
    if best is None:
        return eye
    _dist, cx, cy, bw, bh = best
    # Keep the mesh eye when the white blob is a highlight outside the drawn socket.
    if cx < x0 - 3 or cx > x1 + 3 or cy < y0 - 3 or cy > y1 + 3:
        return eye
    center = Point(cx, cy, max(eye.center.confidence, 0.84))
    return Eye(eye.side, center, center, _eye_contour(cx, cy, max(4.0, bw / 2.0), max(3.0, bh / 2.0)), True)


def _contour_center(brow: Brow) -> Brow:
    if len(brow.contour) < 2:
        return brow
    xs = [p[0] for p in brow.contour]
    ys = [p[1] for p in brow.contour]
    cx = (min(xs) + max(xs)) / 2.0
    cy = float(sorted(ys)[len(ys) // 2])
    return Brow(brow.side, Point(cx, cy, brow.center.confidence), brow.contour, brow.visible)


def snap_brow(rgb: np.ndarray, eye: Eye, brow: Brow, head_height: float) -> Brow:
    """Brow centre is the middle of the brow stroke just above the eye."""
    start = brow
    brow = _contour_center(brow)
    if not eye.visible:
        return brow
    gray = _gray(rgb)
    height, width = gray.shape
    box = _eye_box(eye)
    eye_w = 18.0 if box is None else max(10.0, float(box[2] - box[0]))
    eye_top = eye.center.y - 4 if box is None else float(box[1])
    # Blank charge eyes: the brow is the thin stroke above the lid, not the lid itself.
    if _blank_eye(rgb, eye):
        found = _charge_brow(gray, eye, eye_top, eye_w, head_height)
        if found is None or eye_top - found.y < 12:
            ridge = _brow_ridge(gray, eye, eye_top, eye_w, head_height)
            if ridge is not None:
                found = ridge
        if found is not None:
            return Brow(brow.side, found, ((int(found.x - 10), int(found.y)), (int(found.x + 10), int(found.y))), True)
    band = max(10.0, 0.14 * head_height)
    x0 = int(np.clip(eye.center.x - 0.62 * eye_w, 0, width - 1))
    x1 = int(np.clip(eye.center.x + 0.62 * eye_w, x0 + 2, width))
    y1 = int(np.clip(eye_top - 6, 1, height - 1))
    y0 = int(np.clip(eye_top - band, 0, y1 - 1))
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return _corner_brow_x(start, brow, eye, box)
    skin = float(np.median(crop))
    stroke = crop < min(skin - 16, 165)
    if int(stroke.sum()) < 6:
        return _corner_brow_x(start, brow, eye, box)
    ys, xs = np.nonzero(stroke)
    cutoff = np.percentile(ys, 40)
    keep = ys >= cutoff
    if int(keep.sum()) >= 6:
        ys, xs = ys[keep], xs[keep]
    cx = float(xs.mean() + x0)
    cy = float(ys.mean() + y0)
    if cy >= eye.center.y - 2 or abs(cx - eye.center.x) > 0.7 * eye_w:
        return _corner_brow_x(start, brow, eye, box)
    # Only pull a brow down onto the stroke. Do not drag a good brow sideways.
    if brow.center.y >= cy - 6 or cy > eye.center.y - 0.045 * max(head_height, 40):
        if abs(cx - brow.center.x) > 3 and abs(cx - eye.center.x) + 1 < abs(brow.center.x - eye.center.x):
            moved = Brow(brow.side, Point(cx, brow.center.y, max(brow.center.confidence, 0.75)), brow.contour, True)
            return _corner_brow_x(start, moved, eye, box)
        return _corner_brow_x(start, brow, eye, box)
    lowered = Brow(brow.side, Point(brow.center.x, cy, max(brow.center.confidence, 0.75)), brow.contour, True)
    return _corner_brow_x(start, lowered, eye, box)


def _seat_brow(rgb: np.ndarray, marks: FaceLandmarks, eye: Eye, brow: Brow, plate: bool, lined: bool) -> Brow:
    """Put the brow centre on the stroke: photo mass, or the faint cartoon line."""
    if not eye.visible or not brow.visible:
        return brow
    gray = _gray(rgb)
    box = _eye_box(eye)
    if box is None:
        return brow
    eye_w = max(10.0, float(box[2] - box[0]))
    # A short brow drawn over the eye: the mesh centre sits on the eye, the stroke does not.
    if lined and abs(brow.center.x - eye.center.x) < 6:
        seated = _faint_brow_x(gray, eye, brow, box)
        if seated is not None:
            return seated
        return brow
    if plate and _mustache_bottom(rgb, marks) is not None:
        return _mustache_brow(gray, eye, brow, box)
    if plate:
        return brow
    outer = min(abs(brow.center.x - box[0]), abs(brow.center.x - box[2]))
    if outer > 0.28 * eye_w:
        return brow
    seated = _photo_brow_x(gray, eye, brow, box)
    return seated if seated is not None else brow


def _mustache_brow(gray: np.ndarray, eye: Eye, brow: Brow, box: tuple[int, int, int, int]) -> Brow:
    """On a moustache plate the brow sits over the eye, above the lid."""
    height, width = gray.shape
    y = int(np.clip(brow.center.y, 1, height - 2))
    xa = max(0, box[0])
    xb = min(width, box[2] + 1)
    row = gray[y, xa:xb]
    lid = row.size > 0 and float((row < 140).mean()) > 0.18
    cy = brow.center.y
    cx = brow.center.x
    if lid:
        target = None
        for up in range(y - 1, max(1, y - 14), -1):
            probe = gray[up, xa:xb]
            if probe.size and float((probe < 140).mean()) < 0.06:
                target = up
                break
        if target is not None:
            cy = float(target)
    if abs(cx - eye.center.x) > 8:
        cx = float(0.25 * cx + 0.75 * eye.center.x)
    if lid and cy > eye.center.y - 20:
        cy = float(cy - 6)
    if abs(cx - brow.center.x) < 0.5 and abs(cy - brow.center.y) < 0.5:
        return brow
    return Brow(brow.side, Point(cx, cy, max(brow.center.confidence, 0.74)), brow.contour, True)


def _faint_brow_x(gray: np.ndarray, eye: Eye, brow: Brow, box: tuple[int, int, int, int]) -> Brow | None:
    height, width = gray.shape
    xa = max(0, box[0] - 4)
    xb = min(width, box[2] + 5)
    y0 = int(np.clip(brow.center.y - 3, 0, height - 1))
    y1 = int(np.clip(brow.center.y + 4, y0 + 1, height))
    patch = gray[y0:y1, xa:xb].astype(np.float32)
    if patch.size == 0:
        return None
    ref = float(np.median(patch))
    ys, xs = np.nonzero(patch < ref - 6.0)
    if xs.size < 6:
        return None
    cx = float(np.median(xs) + xa)
    if cx < box[0] - 2 or cx > box[2] + 2:
        return None
    if abs(cx - brow.center.x) < 3:
        return None
    return Brow(brow.side, Point(cx, brow.center.y, max(brow.center.confidence, 0.76)), brow.contour, True)


def _photo_brow_x(gray: np.ndarray, eye: Eye, brow: Brow, box: tuple[int, int, int, int]) -> Brow | None:
    height, width = gray.shape
    xa = max(0, box[0])
    xb = min(width, box[2] + 1)
    y0 = int(np.clip(brow.center.y - 6, 0, height - 1))
    y1 = int(np.clip(brow.center.y + 7, y0 + 1, height))
    patch = gray[y0:y1, xa:xb]
    if patch.size == 0:
        return None
    ys, xs = np.nonzero(patch < 78)
    if xs.size < 8:
        return None
    cx = float(np.median(xs) + xa)
    return Brow(brow.side, Point(cx, brow.center.y, max(brow.center.confidence, 0.76)), brow.contour, True)


def _corner_brow_x(start: Brow, brow: Brow, eye: Eye, box: tuple[int, int, int, int] | None) -> Brow:
    """If the brow centre sits on the outer corner, use the mesh brow centre."""
    if box is None:
        return brow
    eye_w = max(10.0, float(box[2] - box[0]))
    outer = min(abs(brow.center.x - box[0]), abs(brow.center.x - box[2]))
    if outer > 0.22 * eye_w:
        return brow
    if abs(start.center.x - eye.center.x) + 2 >= abs(brow.center.x - eye.center.x):
        return brow
    return Brow(brow.side, Point(start.center.x, brow.center.y, max(brow.center.confidence, 0.75)), brow.contour, True)


def _blank_eye(rgb: np.ndarray, eye: Eye) -> bool:
    gray = _gray(rgb)
    x = int(np.clip(eye.center.x, 0, gray.shape[1] - 1))
    y = int(np.clip(eye.center.y, 0, gray.shape[0] - 1))
    patch = gray[max(0, y - 6):y + 7, max(0, x - 8):x + 9]
    if patch.size == 0 or float(np.median(patch)) < 210:
        return False
    return int((patch < 80).sum()) <= 2


def _charge_brow(gray: np.ndarray, eye: Eye, eye_top: float, eye_w: float, head_height: float) -> Point | None:
    height, width = gray.shape
    half = max(12.0, 0.7 * eye_w)
    x0 = int(np.clip(eye.center.x - half, 0, width - 1))
    x1 = int(np.clip(eye.center.x + half, x0 + 3, width))
    y1 = int(np.clip(eye_top - 2, 2, height - 1))
    y0 = int(np.clip(eye_top - max(14.0, 0.12 * head_height), 0, y1 - 2))
    band = gray[y0:y1, x0:x1]
    if band.size == 0:
        return None
    dark = band < 100
    rows = dark.mean(axis=1)
    if rows.size < 3:
        return None
    i = len(rows) - 1
    while i > 0 and rows[i] > 0.08:
        i -= 1
    if i < 2:
        return None
    peak = int(np.argmax(rows[: i + 1]))
    if float(rows[peak]) < 0.08:
        return None
    ys, xs = np.nonzero(dark[max(0, peak - 2):peak + 3])
    if xs.size < 4:
        return None
    cx = float(np.median(xs) + x0)
    cy = float(np.median(ys) + y0 + max(0, peak - 2))
    if cy >= eye.center.y - 3:
        return None
    # A hit on the lid is too close to the sclera. Lift it onto the brow ridge.
    if eye_top - cy < 8:
        ridge = _brow_ridge(gray, eye, eye_top, eye_w, head_height)
        if ridge is not None:
            return ridge
    return Point(cx, cy, 0.8)


def _brow_ridge(gray: np.ndarray, eye: Eye, eye_top: float, eye_w: float, head_height: float) -> Point | None:
    height, width = gray.shape
    half = max(12.0, 0.55 * eye_w)
    x0 = int(np.clip(eye.center.x - half, 0, width - 1))
    x1 = int(np.clip(eye.center.x + half, x0 + 3, width))
    y1 = int(np.clip(eye_top - 1, 2, height - 1))
    y0 = int(np.clip(eye_top - max(16.0, 0.16 * head_height), 0, y1 - 2))
    band = gray[y0:y1, x0:x1]
    if band.size == 0:
        return None
    dark = (band < 105).astype(np.uint8)
    count, labels, stats, centres = cv2.connectedComponentsWithStats(dark, 8)
    best = None
    for index in range(1, count):
        if int(stats[index][4]) < 12:
            continue
        top = float(stats[index][1] + y0)
        cx = float(centres[index][0] + x0)
        if abs(cx - eye.center.x) > 0.5 * eye_w or top >= eye_top - 7:
            continue
        ys, xs = np.nonzero(labels == index)
        ridge_x, ridge_y = [], []
        for col in np.unique(xs):
            ridge_x.append(int(col))
            ridge_y.append(int(ys[xs == col].min()))
        if len(ridge_x) < 4:
            continue
        rx = float(np.median(ridge_x) + x0)
        ry = float(np.median(ridge_y) + y0)
        if ry >= eye_top - 8:
            continue
        score = abs(rx - eye.center.x)
        if best is None or score < best[0]:
            best = (score, rx, ry)
    if best is None:
        return None
    return Point(best[1], best[2], 0.82)


def _mustache_bottom(rgb: np.ndarray, marks: FaceLandmarks) -> float | None:
    gray = _gray(rgb)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    eye_y = (marks.left_eye.center.y + marks.right_eye.center.y) / 2.0
    cy = int(np.clip((eye_y + marks.nose_tip.y) / 2.0, 0, gray.shape[0] - 1))
    cx = int(np.clip(marks.nose_tip.x + 0.16 * marks.head_width, 0, gray.shape[1] - 1))
    cheek_sat = float(np.median(hsv[max(0, cy - 5):cy + 6, max(0, cx - 5):cx + 6, 1]))
    if cheek_sat < 28:
        return None
    span = max(8.0, marks.chin.y - marks.nose_tip.y)
    y_a = int(marks.nose_tip.y + 3)
    y_b = int(min(gray.shape[0] - 1, marks.nose_tip.y + 0.62 * span))
    half = max(6, int(0.16 * marks.head_width))
    x0 = int(max(0, marks.nose_tip.x - half))
    x1 = int(min(gray.shape[1], marks.nose_tip.x + half))
    if y_b <= y_a + 6 or x1 <= x0:
        return None
    tone = np.median(gray[y_a:y_b, x0:x1], axis=1)
    sat = np.median(hsv[y_a:y_b, x0:x1, 1], axis=1)
    hair = (sat < 40) & (tone > 145)
    start = end = None
    for index, flag in enumerate(hair):
        if flag and start is None and index <= int(0.55 * len(hair)):
            start = index
        if start is not None and flag:
            end = index
        elif start is not None and not flag:
            break
    if start is None or end is None or end - start < 3:
        return None
    return float(y_a + end)


def _lip_under(gray: np.ndarray, mustache_bottom: float, mouth_x: float, head_width: float, chin_y: float) -> float | None:
    height, width = gray.shape
    y0 = int(min(height - 3, mustache_bottom + 1))
    y1 = int(min(height - 1, min(chin_y - 3, mustache_bottom + 0.16 * max(head_width, 40))))
    half = max(8, int(0.12 * head_width))
    x0 = int(max(0, mouth_x - half))
    x1 = int(min(width, mouth_x + half))
    if y1 <= y0 + 2 or x1 <= x0:
        return None
    band = gray[y0:y1, x0:x1].astype(np.float32)
    edge = np.abs(np.diff(band, axis=0)).mean(axis=1)
    if edge.size == 0 or float(edge.max()) < 2.5:
        return None
    return float(y0 + int(np.argmax(edge)) + 1)


def snap_mouth(rgb: np.ndarray, marks: FaceLandmarks) -> tuple[Point, Point, Point, bool]:
    """Mouth centre on the lip line, or on the empty skin just under a moustache."""
    mustache = _mustache_bottom(rgb, marks)
    gray = _gray(rgb)
    chin_y = marks.chin.y
    nose_y = marks.nose_tip.y
    x = marks.mouth_center.x if marks.view != "front" else marks.nose_tip.x
    if mustache is not None:
        blank = _blank_eye(rgb, marks.left_eye) or _blank_eye(rgb, marks.right_eye)
        if marks.view == "front":
            mouth_y = chin_y - 0.34 * max(8.0, chin_y - nose_y)
        elif blank:
            mouth_y = mustache + 0.42 * max(8.0, chin_y - mustache)
        else:
            lip = _lip_under(gray, mustache, x, marks.head_width, chin_y)
            mouth_y = lip if lip is not None else mustache + 0.22 * max(8.0, chin_y - mustache)
        mouth_y = min(chin_y - 4, max(mustache + 4, mouth_y))
        conf = marks.mouth_center.confidence
        center = Point(x, mouth_y, conf)
        left = Point(x - 0.16 * marks.head_width, mouth_y, conf)
        right = Point(x + 0.16 * marks.head_width, mouth_y, conf)
        return left, right, center, True
    y_a = int(nose_y + 8)
    y_b = int(min(gray.shape[0] - 1, chin_y - 6))
    half = max(8, int(0.14 * marks.head_width))
    x0 = int(max(0, marks.nose_tip.x - half))
    x1 = int(min(gray.shape[1], marks.nose_tip.x + half))
    if y_b > y_a + 4 and x1 > x0 and marks.backend != "mediapipe_face_landmarker":
        band = gray[y_a:y_b, x0:x1].astype(np.float32)
        edge = np.abs(np.diff(band, axis=0)).mean(axis=1)
        if edge.size and float(edge.max()) >= 3.0:
            mouth_y = float(y_a + int(edge.argmax()) + 1)
            if nose_y + 4 < mouth_y < chin_y - 3:
                conf = marks.mouth_center.confidence
                return (
                    Point(marks.mouth_left.x, mouth_y, conf),
                    Point(marks.mouth_right.x, mouth_y, conf),
                    Point(marks.mouth_center.x, mouth_y, conf),
                    False,
                )
    if marks.view == "front" and marks.mouth_center.y < nose_y + 0.39 * max(8.0, chin_y - nose_y):
        seat = nose_y + 0.40 * max(8.0, chin_y - nose_y)
        conf = marks.mouth_center.confidence
        return (
            Point(marks.mouth_left.x, seat, conf),
            Point(marks.mouth_right.x, seat, conf),
            Point(marks.nose_tip.x, seat, conf),
            marks.mouth_empty,
        )
    return marks.mouth_left, marks.mouth_right, marks.mouth_center, marks.mouth_empty


def snap_chin(rgba: np.ndarray, marks: FaceLandmarks) -> Point:
    """On a cut-out plate the chin is the bottom of the jaw under the mouth."""
    if int(rgba[..., 3].min()) >= 250:
        return marks.chin
    alpha = rgba[..., 3]
    gray = rgba[..., :3].mean(axis=2)
    height, width = alpha.shape
    x = int(np.clip(marks.mouth_center.x, 0, width - 1))
    half = max(8, int(0.08 * marks.head_width))
    y_start = int(np.clip(marks.mouth_center.y + 4, 0, height - 1))
    last = None
    for y in range(height - 1, y_start, -1):
        xa, xb = max(0, x - half), min(width, x + half + 1)
        ok = (alpha[y, xa:xb] > 40) & (gray[y, xa:xb] > 55)
        if int(ok.sum()) >= 4:
            xs = np.nonzero(ok)[0]
            last = Point(float(xs.mean() + xa), float(y), max(marks.chin.confidence, 0.7))
            break
    if last is None or last.y <= marks.mouth_center.y + 4:
        return marks.chin
    if marks.view == "profile":
        return marks.chin
    if last.y - marks.chin.y < 0.04 * max(marks.head_height, 40):
        return marks.chin
    if last.y - marks.chin.y > 0.22 * marks.head_height and marks.chin.y > marks.mouth_center.y + 6:
        return marks.chin
    return last


def geometry_ok(marks: FaceLandmarks) -> bool:
    eye_y = min(
        marks.left_eye.center.y if marks.left_eye.visible else 1e9,
        marks.right_eye.center.y if marks.right_eye.visible else 1e9,
    )
    if eye_y >= marks.nose_tip.y - 2:
        return False
    if not (marks.nose_tip.y < marks.mouth_center.y < marks.chin.y):
        return False
    for eye, brow in ((marks.left_eye, marks.left_brow), (marks.right_eye, marks.right_brow)):
        if not eye.visible:
            continue
        if brow.center.y >= eye.center.y - 1:
            return False
        if eye.center.y - brow.center.y > 0.28 * marks.head_height:
            return False
        if abs(brow.center.x - eye.center.x) > 0.28 * marks.head_width:
            return False
    if marks.view == "front":
        if abs(marks.left_eye.center.y - marks.right_eye.center.y) > 0.08 * marks.head_height:
            return False
        if abs(marks.left_brow.center.y - marks.right_brow.center.y) > 0.10 * marks.head_height:
            return False
    return True


def _profile_visible(rgba: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    if int(rgba[..., 3].min()) < 250:
        return rgba[..., 3] > 12
    gray = _gray(rgb)
    # Studio profile: the lit face is brighter than the coat and the far background is uneven.
    return gray > 48


def locate_profile(rgba: np.ndarray, rgb: np.ndarray) -> FaceLandmarks | None:
    """Profile landmarks from the pupil, the brow, and the silhouette."""
    gray = _gray(rgb)
    height, width = gray.shape
    cartoon = int(rgba[..., 3].min()) < 250
    visible = _profile_visible(rgba, rgb)
    if cartoon:
        dark = visible & (gray < 70)
        dark[: int(0.42 * height)] = False
        dark[int(0.68 * height) :] = False
        # The eye sits on the face side, not in the hair mass behind the skull.
        count, _labels, stats, centres = cv2.connectedComponentsWithStats(dark.astype(np.uint8), 8)
        eye = None
        for index in range(1, count):
            area = int(stats[index][4])
            if area < 12 or area > 400:
                continue
            cx, cy = float(centres[index][0]), float(centres[index][1])
            if cx > 0.42 * width:
                continue
            if eye is None or area > eye[0]:
                eye = (area, cx, cy)
        if eye is None:
            return None
        eye_x, eye_y = eye[1], eye[2]
        facing_left = True
    else:
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        band = blur[int(0.28 * height):int(0.40 * height), int(0.55 * width):int(0.78 * width)]
        if band.size == 0:
            return None
        yy, xx = np.unravel_index(int(np.argmin(band)), band.shape)
        x0 = int(0.55 * width) + int(xx)
        y0 = int(0.28 * height) + int(yy)
        crop = gray[max(0, y0 - 12):y0 + 13, max(0, x0 - 16):x0 + 17]
        dark = crop <= np.percentile(crop, 22)
        ys, xs = np.nonzero(dark)
        if xs.size < 4:
            eye_x, eye_y = float(x0), float(y0)
        else:
            eye_x = float(xs.mean() + max(0, x0 - 16))
            eye_y = float(ys.mean() + max(0, y0 - 12))
        facing_left = False
    brow = _profile_brow_point(gray, eye_x, eye_y, cartoon)
    nose = _profile_nose_point(gray, visible, eye_x, eye_y, facing_left, cartoon)
    mouth, chin = _profile_mouth_chin_point(gray, visible, nose, eye_y, facing_left, cartoon, height)
    side = "left" if facing_left else "right"
    hidden = "right" if facing_left else "left"
    eye_pt = Point(eye_x, eye_y, 0.82)
    contour = _eye_contour(eye_x, eye_y, 8.0, 5.0)
    vis_eye = Eye(side, eye_pt, eye_pt, contour, True)
    hid_eye = Eye(hidden, eye_pt, eye_pt, contour, False)
    left_eye, right_eye = (vis_eye, hid_eye) if facing_left else (hid_eye, vis_eye)
    vis_brow = Brow(side, brow, ((int(brow.x - 8), int(brow.y)), (int(brow.x + 8), int(brow.y))), True)
    hid_brow = Brow(hidden, brow, vis_brow.contour, False)
    left_brow, right_brow = (vis_brow, hid_brow) if facing_left else (hid_brow, vis_brow)
    return FaceLandmarks(
        view="profile", width=width, height=height,
        left_eye=left_eye, right_eye=right_eye, left_brow=left_brow, right_brow=right_brow,
        nose_tip=nose, mouth_left=mouth, mouth_right=mouth, mouth_center=mouth, chin=chin,
        axis=(Point(eye_x, max(0.0, eye_y - 18), 0.6), chin),
        head_width=float(max(40.0, abs(nose.x - eye_x) * 3.2)),
        head_height=float(max(40.0, chin.y - brow.y + 24)),
        confidence=0.76, backend="profile_silhouette", mouth_empty=False,
    )


def _profile_brow_point(gray: np.ndarray, eye_x: float, eye_y: float, cartoon: bool) -> Point:
    height, width = gray.shape
    x0 = int(np.clip(eye_x - 24, 0, width - 1))
    x1 = int(np.clip(eye_x + 28, x0 + 3, width))
    y1 = int(np.clip(eye_y - 6, 2, height - 1))
    y0 = int(np.clip(eye_y - 36, 0, y1 - 2))
    band = gray[y0:y1, x0:x1].astype(np.float32)
    if band.size == 0:
        return Point(eye_x + 8, eye_y - 18, 0.4)
    if cartoon:
        # The drawn brow is only a little darker than the forehead.
        ref = cv2.blur(band, (1, 7))
        stroke = band < ref - 3.5
        # The lid is the dark row just above the eye. The brow is the faint stroke higher up.
        if stroke.shape[0] > 6:
            stroke[-4:] = False
    else:
        stroke = band < np.percentile(band, 32)
    if int(stroke.sum()) < 4:
        return Point(eye_x + (12 if cartoon else -2), eye_y - 19, 0.45)
    ys, xs = np.nonzero(stroke)
    cy = float(np.median(ys) + y0)
    if cartoon and cy > eye_y - 12:
        return Point(eye_x + 12, eye_y - 19, 0.55)
    cx = float(np.median(xs) + x0)
    if not cartoon:
        # Keep the brow centre over the eye, not on the outer tail.
        near = xs[(xs + x0) >= eye_x - 16]
        near = near[(near + x0) <= eye_x + 16]
        if near.size >= 4:
            cx = float(np.median(near) + x0)
    return Point(cx, cy, 0.74)


def _profile_nose_point(gray, visible, eye_x, eye_y, facing_left, cartoon) -> Point:
    height, width = gray.shape
    if cartoon:
        best = None
        for y in range(int(eye_y + 20), min(height, int(eye_y + 0.28 * height))):
            xs = np.nonzero(visible[y])[0]
            if xs.size == 0:
                continue
            edge = int(xs.min() if facing_left else xs.max())
            score = -edge if facing_left else edge
            if best is None or score > best[0]:
                best = (score, edge, y)
        if best is None:
            return Point(eye_x, eye_y + 80, 0.4)
        return Point(float(best[1]), float(best[2]), 0.8)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    best = None
    for y in range(int(eye_y + 24), min(height - 1, int(eye_y + 90))):
        row = blur[y, int(eye_x):min(width - 1, int(eye_x + 90))].astype(np.float32)
        if row.size < 6:
            continue
        drop = np.diff(row)
        k = int(np.argmin(drop))
        if float(drop[k]) > -8:
            continue
        x = float(eye_x + k)
        if best is None or x > best[0]:
            best = (x, float(y))
    if best is None:
        return Point(eye_x + 46, eye_y + 58, 0.4)
    return Point(best[0], best[1], 0.78)


def _profile_mouth_chin_point(gray, visible, nose, eye_y, facing_left, cartoon, height):
    width = gray.shape[1]
    if cartoon:
        # Mouth: the lip notch where the silhouette steps back from the nose.
        mouth_y = nose.y + 33
        mouth_x = nose.x + 40
        lip_x = []
        lip_y = []
        for y in range(int(nose.y + 30), min(height - 1, int(nose.y + 42))):
            xs = np.nonzero(visible[y])[0]
            if xs.size < 8:
                continue
            edge = int(xs.min())
            xa, xb = edge + 5, min(width, edge + 28)
            if xb - xa < 6:
                continue
            ref = float(np.median(gray[y, edge + 10:min(width, edge + 26)]))
            dark = np.nonzero((gray[y, xa:xb] < ref - 6) & visible[y, xa:xb])[0]
            if dark.size >= 2:
                lip_x.extend((dark + xa).tolist())
                lip_y.extend([y] * int(dark.size))
        if lip_x:
            mouth_x = float(np.median(lip_x))
            mouth_y = float(np.median(lip_y))
        chin_y = mouth_y + 59
        chin_x = mouth_x + 22
        jaw = None
        for y in range(int(mouth_y + 20), min(height - 1, int(mouth_y + 80))):
            xs = np.nonzero(visible[y])[0]
            if xs.size < 4:
                continue
            edge = int(xs.min())
            # Jaw corner: still forward, just before the neck recedes.
            if jaw is None or edge <= jaw[0] + 2:
                jaw = (edge, y)
            elif edge > jaw[0] + 5:
                break
        if jaw is not None:
            chin_x, chin_y = float(jaw[0] - 3), float(jaw[1])
        return Point(mouth_x, mouth_y, 0.74), Point(chin_x, chin_y, 0.72)
    # Photo: lips sit where the cheek drops into the moustache and beard.
    mouth_y = nose.y + 54
    mouth_x = nose.x - 12
    x = int(np.clip(nose.x - 18, 1, width - 2))
    prev = float(gray[int(np.clip(nose.y + 8, 0, height - 1)), x])
    for y in range(int(nose.y + 36), min(height - 1, int(nose.y + 80))):
        tone = float(gray[y, x])
        if prev - tone > 16 and tone < 100:
            mouth_y = float(y)
            break
        prev = tone
    chin_y = mouth_y + 70
    chin_x = nose.x + 8
    # Chin bottom: the last beard row before the collar goes dark.
    for y in range(int(mouth_y + 40), min(height - 2, int(mouth_y + 100))):
        tone = float(np.median(gray[y, max(0, x - 8):x + 9]))
        nxt = float(np.median(gray[min(height - 1, y + 6), max(0, x - 8):x + 9]))
        if tone > 88 and nxt < 70:
            chin_y = float(y)
            break
    return Point(mouth_x, float(mouth_y), 0.7), Point(chin_x, float(chin_y), 0.68)


def _nostril_tip(rgb: np.ndarray, marks: FaceLandmarks) -> Point | None:
    """Cartoon nose tip: the short dark nostril stroke, not the side of the nose."""
    gray = _gray(rgb)
    height, width = gray.shape
    eye_y = min(
        marks.left_eye.center.y if marks.left_eye.visible else 1e9,
        marks.right_eye.center.y if marks.right_eye.visible else 1e9,
    )
    y0 = int(np.clip(eye_y + 0.16 * marks.head_height, 0, height - 2))
    y1 = int(np.clip(marks.mouth_center.y - 6, y0 + 4, height - 1))
    x0 = int(np.clip(marks.nose_tip.x - 0.16 * marks.head_width, 0, width - 2))
    x1 = int(np.clip(marks.nose_tip.x + 0.16 * marks.head_width, x0 + 4, width))
    band = gray[y0:y1, x0:x1]
    if band.size == 0:
        return None
    # Longest dark run on the nostril rows, ignoring specks and the window edge.
    best = None
    for row in range(band.shape[0]):
        xs = np.nonzero(band[row] < 70)[0]
        if xs.size < 4:
            continue
        start = prev = int(xs[0])
        runs = []
        for value in xs[1:]:
            value = int(value)
            if value <= prev + 2:
                prev = value
                continue
            runs.append((start, prev))
            start = prev = value
        runs.append((start, prev))
        for a, b in runs:
            if b - a < 4 or a <= 1 or b >= band.shape[1] - 2:
                continue
            score = b - a
            if best is None or score > best[0]:
                best = (score, 0.5 * (a + b) + x0, float(row + y0))
    if best is None:
        return None
    tip = Point(float(best[1]), float(best[2]), 0.78)
    if abs(tip.y - marks.nose_tip.y) > 16:
        return None
    return tip


def _mouth_line(rgb: np.ndarray, marks: FaceLandmarks) -> Point | None:
    """Centre of the drawn mouth line under the nose."""
    gray = _gray(rgb)
    height, width = gray.shape
    y0 = int(np.clip(marks.nose_tip.y + 8, 0, height - 2))
    y1 = int(np.clip(min(marks.chin.y - 8, marks.nose_tip.y + 0.42 * marks.head_height), y0 + 3, height - 1))
    half = max(10, int(0.16 * marks.head_width))
    x0 = int(np.clip(marks.nose_tip.x - half, 0, width - 2))
    x1 = int(np.clip(marks.nose_tip.x + half, x0 + 4, width))
    band = gray[y0:y1, x0:x1]
    if band.size == 0:
        return None
    dark = band < min(100, float(np.percentile(band, 16)))
    rows = dark.mean(axis=1)
    if rows.size == 0 or float(rows.max()) < 0.08:
        return None
    peak = int(np.argmax(rows))
    ys, xs = np.nonzero(dark[max(0, peak - 1):peak + 2])
    if xs.size < 3:
        return None
    return Point(float(np.median(xs) + x0), float(np.median(ys) + y0 + max(0, peak - 1)), 0.74)


def refine(rgba: np.ndarray, rgb: np.ndarray, marks: FaceLandmarks) -> FaceLandmarks:
    if marks.view == "profile":
        located = locate_profile(rgba, rgb)
        if located is not None:
            marks = located
        conf = marks.confidence if geometry_ok(marks) else min(marks.confidence, 0.35)
        return _replace(marks, confidence=conf)
    left = snap_blank_eye(rgb, marks.left_eye)
    right = snap_blank_eye(rgb, marks.right_eye)
    marks = _replace(marks, left_eye=left, right_eye=right)
    left_brow = snap_brow(rgb, marks.left_eye, marks.left_brow, marks.head_height)
    right_brow = snap_brow(rgb, marks.right_eye, marks.right_brow, marks.head_height)
    plate = int(rgba[..., 3].min()) < 250
    lined = plate and _mustache_bottom(rgb, marks) is None
    left_brow = _seat_brow(rgb, marks, marks.left_eye, left_brow, plate, lined)
    right_brow = _seat_brow(rgb, marks, marks.right_eye, right_brow, plate, lined)
    marks = _replace(marks, left_brow=left_brow, right_brow=right_brow)
    mouth_l, mouth_r, mouth_c, empty = snap_mouth(rgb, marks)
    marks = _replace(marks, mouth_left=mouth_l, mouth_right=mouth_r, mouth_center=mouth_c, mouth_empty=empty)
    if lined and marks.view != "front":
        tip = _nostril_tip(rgb, marks)
        if tip is not None and abs(tip.y - marks.nose_tip.y) < 0.08 * marks.head_height:
            marks = _replace(marks, nose_tip=tip)
            # The closed mouth sits under the nostril centre on a three-quarter plate.
            mouth_y = marks.mouth_center.y
            marks = _replace(
                marks,
                mouth_center=Point(tip.x, mouth_y, marks.mouth_center.confidence),
                mouth_left=Point(tip.x - 0.10 * marks.head_width, mouth_y, marks.mouth_left.confidence),
                mouth_right=Point(tip.x + 0.10 * marks.head_width, mouth_y, marks.mouth_right.confidence),
            )
    chin = snap_chin(rgba, marks)
    marks = _replace(marks, chin=chin, axis=(marks.axis[0], chin))
    conf = marks.confidence if geometry_ok(marks) else min(marks.confidence, 0.35)
    return _replace(marks, confidence=conf)


def candidate_score(marks: FaceLandmarks) -> float:
    """Higher is a more usable face. Geometry failures lose to a consistent rival."""
    score = float(marks.confidence)
    if geometry_ok(marks):
        score += 1.0
    else:
        score -= 1.0
    return score
