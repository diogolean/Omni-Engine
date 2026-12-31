"""Deterministic line-and-colour fallback for cartoons, charges, and profiles."""
from __future__ import annotations

import cv2
import numpy as np

from .types import Brow, Eye, FaceLandmarks, Point

cv2.setNumThreads(1)


def content_mask(rgba: np.ndarray) -> np.ndarray:
    """Visible pixels. Transparent plates use alpha; photos use distance from the corner colour."""
    alpha = rgba[..., 3]
    if int(alpha.min()) < 250:
        return alpha > 12
    rgb = rgba[..., :3].astype(np.int16)
    corners = np.stack(
        [rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1], rgb[0, rgb.shape[1] // 2]],
        axis=0,
    )
    bg = np.median(corners, axis=0)
    dist = np.linalg.norm(rgb - bg, axis=2)
    mask = dist > 18
    if mask.mean() < 0.02 or mask.mean() > 0.98:
        gray = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2GRAY)
        mask = gray < 250
    kernel = np.ones((5, 5), np.uint8)
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    return closed.astype(bool)


def content_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    height, width = mask.shape
    if xs.size == 0:
        return (0, 0, width, height)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _skin_mask(rgb: np.ndarray, visible: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    y, cr, cb = ycrcb[..., 0], ycrcb[..., 1], ycrcb[..., 2]
    skin = (cr > 130) & (cr < 180) & (cb > 80) & (cb < 140) & (y > 40)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    light = (hsv[..., 2] > 50) & (hsv[..., 1] < 160)
    guess = visible & (skin | ((hsv[..., 0] < 30) & light & (y > 60)))
    if guess.mean() < 0.01:
        # Charge / ink: the face is the large filled region inside the outline.
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        guess = visible & (gray > 40) & (gray < 245)
    kernel = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(guess.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)


def _blobs(mask: np.ndarray, min_area: float, max_area: float) -> list[tuple[float, float, float, tuple[int, int, int, int], np.ndarray]]:
    count, labels, stats, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    found = []
    for index in range(1, count):
        area = float(stats[index][4])
        if area < min_area or area > max_area:
            continue
        x, y, w, h = (int(stats[index][i]) for i in range(4))
        contour = np.column_stack(np.nonzero(labels == index)[::-1])
        found.append((float(centres[index][0]), float(centres[index][1]), area, (x, y, x + w, y + h), contour))
    found.sort(key=lambda row: (-row[2], row[1], row[0]))
    return found


def _contour_from_box(box: tuple[int, int, int, int], n: int = 12) -> tuple[tuple[int, int], ...]:
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    rx, ry = max(1.0, (x1 - x0) / 2.0), max(1.0, (y1 - y0) / 2.0)
    pts = []
    for i in range(n):
        angle = 2.0 * np.pi * i / n
        pts.append((int(round(cx + rx * np.cos(angle))), int(round(cy + ry * np.sin(angle)))))
    return tuple(pts)


def _eye_from_box(box: tuple[int, int, int, int], pupil: tuple[float, float], side: str, confidence: float, visible: bool = True) -> Eye:
    x0, y0, x1, y1 = box
    center = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
    return Eye(
        side=side,
        center=Point(center[0], center[1], confidence),
        pupil=Point(pupil[0], pupil[1], confidence),
        contour=_contour_from_box(box),
        visible=visible,
    )


def _pupil_in(gray: np.ndarray, box: tuple[int, int, int, int]) -> tuple[float, float]:
    x0, y0, x1, y1 = box
    crop = gray[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)]
    if crop.size == 0:
        return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
    # Prefer the dark pupil mass; blank cartoon eyes fall back to the box centre.
    if float(crop.min()) < float(np.median(crop)) - 18:
        dark = crop <= float(crop.min()) + 18
        ys, xs = np.nonzero(dark)
        if xs.size:
            return (float(x0 + xs.mean()), float(y0 + ys.mean()))
    return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)


def _find_eyes(rgb: np.ndarray, gray: np.ndarray, face: np.ndarray, box: tuple[int, int, int, int], view: str) -> list[tuple[tuple[int, int, int, int], tuple[float, float]]]:
    x0, y0, x1, y1 = box
    fw, fh = max(1, x1 - x0), max(1, y1 - y0)
    roi = np.zeros(gray.shape, bool)
    top = y0 + int(0.18 * fh)
    bot = y0 + int(0.58 * fh)
    roi[top:bot, x0:x1] = face[top:bot, x0:x1]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    white = roi & (gray > 200) & (hsv[..., 1] < 50)
    dark = roi & (gray < max(40, int(np.percentile(gray[roi], 25)) if roi.any() else 40))
    min_area = max(8.0, fw * fh * 0.0008)
    max_area = fw * fh * 0.08

    def collect(source: np.ndarray) -> list[tuple[tuple[int, int, int, int], tuple[float, float], float]]:
        found: list[tuple[tuple[int, int, int, int], tuple[float, float], float]] = []
        for _cx, _cy, area, eye_box, _contour in _blobs(source, min_area, max_area):
            bw, bh = eye_box[2] - eye_box[0], eye_box[3] - eye_box[1]
            if bw < 3 or bh < 2:
                continue
            aspect = bw / max(1, bh)
            if aspect < 0.45 or aspect > 4.5:
                continue
            found.append((eye_box, _pupil_in(gray, eye_box), area))
        found.sort(key=lambda row: (row[0][0], -row[2], row[0][1]))
        return found

    def centre(eye_box: tuple[int, int, int, int]) -> tuple[float, float]:
        return ((eye_box[0] + eye_box[2]) / 2.0, (eye_box[1] + eye_box[3]) / 2.0)

    def dedupe(rows: list[tuple[tuple[int, int, int, int], tuple[float, float], float]]) -> list[tuple[tuple[int, int, int, int], tuple[float, float], float]]:
        kept: list[tuple[tuple[int, int, int, int], tuple[float, float], float]] = []
        for eye_box, pupil, area in rows:
            cx, cy = centre(eye_box)
            if any(abs(cx - centre(prev)[0]) < fw * 0.08 and abs(cy - centre(prev)[1]) < fh * 0.08 for prev, _p, _a in kept):
                continue
            kept.append((eye_box, pupil, area))
        return kept

    def best_pair(rows: list[tuple[tuple[int, int, int, int], tuple[float, float], float]]) -> list[tuple[tuple[int, int, int, int], tuple[float, float]]] | None:
        # A nose or a brow sits between the eyes. Take the pair on one row, not the first two blobs.
        best = None
        for i, left in enumerate(rows):
            for right in rows[i + 1:]:
                lx, ly = centre(left[0])
                rx, ry = centre(right[0])
                if rx - lx < fw * 0.12:
                    continue
                if abs(ly - ry) > fh * 0.12:
                    continue
                score = (left[2] + right[2], rx - lx, -abs(ly - ry))
                if best is None or score > best[0]:
                    best = (score, left, right)
        if best is None:
            return None
        pair = sorted((best[1], best[2]), key=lambda row: row[0][0])
        return [(pair[0][0], pair[0][1]), (pair[1][0], pair[1][1])]

    white_eyes = dedupe(collect(white))
    dark_eyes = dedupe(collect(dark))
    if view == "profile":
        pool = white_eyes or dark_eyes
        if not pool:
            return []
        # One visible eye: the largest blob in the eye band.
        chosen = max(pool, key=lambda row: (row[2], -centre(row[0])[1]))
        return [(chosen[0], chosen[1])]
    paired = best_pair(white_eyes) or best_pair(dark_eyes) or best_pair(dedupe(white_eyes + dark_eyes))
    if paired is not None:
        return paired
    pool = white_eyes or dark_eyes
    if not pool:
        return []
    chosen = max(pool, key=lambda row: row[2])
    return [(chosen[0], chosen[1])]


def _brow_above(gray: np.ndarray, face: np.ndarray, eye_box: tuple[int, int, int, int], head: tuple[int, int, int, int]) -> tuple[Point, tuple[tuple[int, int], ...]]:
    x0, y0, x1, y1 = eye_box
    hx0, hy0, hx1, hy1 = head
    pad = max(2, (x1 - x0) // 4)
    top = max(hy0, y0 - max(8, (y1 - y0) * 2))
    band = np.zeros(gray.shape, bool)
    band[top:y0, max(hx0, x0 - pad):min(hx1, x1 + pad)] = True
    band &= face | (gray < 90)
    dark = band & (gray < max(70, int(np.median(gray[band])) - 10 if band.any() else 70))
    ys, xs = np.nonzero(dark)
    if xs.size < 4:
        cy = max(hy0, y0 - max(4, (y1 - y0)))
        cx = (x0 + x1) / 2.0
        contour = ((x0, int(cy)), (int(cx), int(cy) - 2), (x1, int(cy)))
        return Point(cx, float(cy), 0.45), contour
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    step = max(1, len(xs) // 8)
    contour = tuple((int(xs[i]), int(ys[i])) for i in range(0, len(xs), step))
    return Point(float(xs.mean()), float(ys.mean()), 0.7), contour


def _profile_facing(mask: np.ndarray, box: tuple[int, int, int, int]) -> int:
    """+1 when the nose points right, -1 when it points left.

    Hair hangs behind the skull, so the nose is the side whose edge sticks out
    farther than the median edge of that same side.
    """
    x0, y0, x1, y1 = box
    mid0 = y0 + int(0.32 * (y1 - y0))
    mid1 = y0 + int(0.58 * (y1 - y0))
    lefts, rights = [], []
    for y in range(mid0, max(mid0 + 1, mid1)):
        xs = np.nonzero(mask[y])[0]
        xs = xs[(xs >= x0) & (xs < x1)]
        if xs.size:
            lefts.append(int(xs.min()))
            rights.append(int(xs.max()))
    if not lefts:
        return -1
    left_span = float(np.median(lefts) - min(lefts))
    right_span = float(max(rights) - np.median(rights))
    return 1 if right_span >= left_span else -1


def _nose_chin_profile(mask: np.ndarray, box: tuple[int, int, int, int], facing: int) -> tuple[Point, Point]:
    x0, y0, x1, y1 = box
    best = None
    rows = range(y0 + int(0.30 * (y1 - y0)), y0 + int(0.70 * (y1 - y0)))
    for y in rows:
        xs = np.nonzero(mask[y])[0]
        if xs.size == 0:
            continue
        edge = int(xs.max() if facing > 0 else xs.min())
        score = edge if facing > 0 else -edge
        if best is None or score > best[0]:
            best = (score, edge, y)
    if best is None:
        nose = Point((x0 + x1) / 2.0, y0 + 0.48 * (y1 - y0), 0.4)
    else:
        nose = Point(float(best[1]), float(best[2]), 0.75)
    # Chin: the jaw under the mouth, not the tip of a hanging beard.
    chin_y = nose.y + 0.42 * (y1 - y0)
    chin_x = nose.x - facing * 0.10 * (x1 - x0)
    mouth_y = int(nose.y + 0.18 * (y1 - y0))
    best = None
    for y in range(mouth_y, min(y1 - 1, int(nose.y + 0.55 * (y1 - y0)))):
        xs = np.nonzero(mask[y])[0]
        xs = xs[(xs >= x0) & (xs < x1)]
        if xs.size < 4:
            continue
        front = int(xs.max() if facing > 0 else xs.min())
        # After the lips the front edge recedes toward the neck.
        recede = (nose.x - front) if facing > 0 else (front - nose.x)
        if best is None or recede < best[0]:
            best = (recede, float(front - facing * 0.10 * max(8, xs.max() - xs.min())), float(y))
        elif recede > best[0] + 4:
            break
    if best is not None:
        chin_x, chin_y = best[1], best[2]
    return nose, Point(float(chin_x), float(chin_y), 0.7)


def _nose_front(gray: np.ndarray, face: np.ndarray, eyes: list, box: tuple[int, int, int, int], view: str) -> Point:
    x0, y0, x1, y1 = box
    if eyes:
        eye_y = float(np.mean([(b[1] + b[3]) / 2.0 for b, _p in eyes]))
        eye_x = float(np.mean([(b[0] + b[2]) / 2.0 for b, _p in eyes]))
    else:
        eye_y = y0 + 0.38 * (y1 - y0)
        eye_x = (x0 + x1) / 2.0
    # Nose tip is the shaded protrusion under the eye line, on the face axis.
    top = int(eye_y + 0.06 * (y1 - y0))
    bot = int(eye_y + 0.38 * (y1 - y0))
    col = int(np.clip(eye_x, x0, x1 - 1))
    if view == "three_quarter_left":
        col = int(np.clip(eye_x - 0.04 * (x1 - x0), x0, x1 - 1))
    elif view == "three_quarter_right":
        col = int(np.clip(eye_x + 0.04 * (x1 - x0), x0, x1 - 1))
    band = gray[top:bot, max(x0, col - 8):min(x1, col + 9)]
    if band.size:
        local = cv2.GaussianBlur(band, (5, 5), 0)
        yy, xx = np.unravel_index(int(np.argmin(local)), local.shape)
        return Point(float(max(x0, col - 8) + xx), float(top + yy), 0.62)
    return Point(float(col), float((top + bot) / 2.0), 0.4)


def _mustache_bottom(rgb: np.ndarray, gray: np.ndarray, nose: Point, chin: Point, box: tuple[int, int, int, int]) -> int | None:
    x0, _y0, x1, _y1 = box
    y_a = int(nose.y + 2)
    y_b = int(nose.y + 0.55 * max(8.0, chin.y - nose.y))
    if y_b <= y_a:
        return None
    band = gray[y_a:y_b, x0:x1]
    if band.size == 0:
        return None
    light = band > 175
    # White / grey moustache: a wide light stripe under the nose.
    rows = light.mean(axis=1)
    hits = np.nonzero(rows > 0.12)[0]
    if hits.size < 2:
        return None
    return int(y_a + hits.max())


def _mouth(gray: np.ndarray, rgb: np.ndarray, nose: Point, chin: Point, box: tuple[int, int, int, int], view: str, facing: int) -> tuple[Point, Point, Point, bool]:
    x0, _y0, x1, _y1 = box
    mustache = _mustache_bottom(rgb, gray, nose, chin, box)
    span = max(8.0, chin.y - nose.y)
    seat_y = nose.y + 0.375 * span
    if mustache is not None:
        seat_y = max(seat_y, mustache + 0.08 * span)
    if view == "profile":
        # Lips sit farther below the nose than the frontal seat, especially under a beard.
        seat_y = max(seat_y, nose.y + 0.62 * span)
        seat_x = nose.x - facing * 0.10 * (x1 - x0)
        half = 0.08 * (x1 - x0)
        left = Point(seat_x - half, seat_y, 0.55)
        right = Point(seat_x + half, seat_y, 0.55)
        return left, right, Point(seat_x, seat_y, 0.55), True
    # Search a dark or lip-coloured slit under the moustache / nose.
    y_a = int(seat_y - 0.08 * span)
    y_b = int(min(chin.y - 2, seat_y + 0.18 * span))
    xa = int(max(x0, nose.x - 0.22 * (x1 - x0)))
    xb = int(min(x1, nose.x + 0.22 * (x1 - x0)))
    crop = gray[max(0, y_a):max(y_a + 1, y_b), xa:xb]
    empty = True
    cx, cy = float(nose.x), float(seat_y)
    half = 0.12 * (x1 - x0)
    if crop.size:
        dark = crop < max(50, int(np.median(crop)) - 18)
        if dark.mean() > 0.04:
            ys, xs = np.nonzero(dark)
            cx = float(xa + xs.mean())
            cy = float(y_a + ys.mean())
            half = max(half, float(xs.max() - xs.min()) / 2.0)
            empty = False
    left = Point(cx - half, cy, 0.6 if not empty else 0.45)
    right = Point(cx + half, cy, 0.6 if not empty else 0.45)
    return left, right, Point(cx, cy, 0.6 if not empty else 0.45), empty


def _composite_rgb(rgba: np.ndarray) -> np.ndarray:
    alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    rgb = rgba[..., :3].astype(np.float32)
    grey = np.full_like(rgb, 168.0)
    return np.clip(rgb * alpha + grey * (1.0 - alpha), 0, 255).astype(np.uint8)


def _opaque_profile(rgb: np.ndarray, gray: np.ndarray) -> tuple[tuple[int, int, int, int], Point, Point, tuple[int, int, int, int], int] | None:
    """Studio profile: bright forehead, dark eye under it, nose on the open side."""
    height, width = gray.shape
    mask = ((gray > 198) & (np.arange(height)[:, None] < int(height * 0.42))).astype(np.uint8)
    count, _labels, stats, centres = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return None
    index = max(range(1, count), key=lambda i: stats[i][4])
    if stats[index][4] < height * width * 0.004:
        return None
    x, y, bw, bh = (int(stats[index][i]) for i in range(4))
    eye_y0, eye_y1 = min(height - 2, y + int(0.55 * bh)), min(height, y + bh + max(16, bh // 4))
    eye_x0, eye_x1 = max(0, x), min(width, x + bw)
    roi = gray[eye_y0:eye_y1, eye_x0:eye_x1]
    if roi.size == 0:
        return None
    blur = cv2.GaussianBlur(roi, (9, 9), 0)
    yy, xx = np.unravel_index(int(np.argmin(blur)), blur.shape)
    eye_cx, eye_cy = float(eye_x0 + xx), float(eye_y0 + yy)
    facing = 1 if eye_cx >= (x + bw / 2.0) else -1
    half = max(8.0, bw * 0.08)
    eye_box = (int(eye_cx - half), int(eye_cy - half * 0.6), int(eye_cx + half), int(eye_cy + half * 0.6))
    # Nose tip: the strongest vertical edge past the eye. Brightness alone
    # walks into a studio background that matches the cheek.
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    grad = np.abs(cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3))
    reach = max(36, int(0.55 * bw))
    row0 = int(np.clip(eye_cy + 16, 0, height - 1))
    row1 = int(np.clip(eye_cy + max(48, int(0.42 * bh)), row0 + 1, height))
    best = None
    for row in range(row0, row1):
        if facing > 0:
            xa, xb = int(eye_cx + 6), min(width - 1, int(eye_cx + reach))
        else:
            xa, xb = max(0, int(eye_cx - reach)), int(eye_cx - 6)
        if xb - xa < 4:
            continue
        sl = grad[row, xa:xb]
        peak = float(sl.max())
        if peak < 36:
            continue
        edge = float(xa + int(np.argmax(sl)))
        score = edge if facing > 0 else -edge
        if best is None or score > best[0]:
            best = (score, edge, float(row), peak)
    if best is None:
        nose_x = float(x + bw) if facing > 0 else float(x)
        nose_y = float(eye_cy + max(28.0, bh * 0.38))
    else:
        nose_x, nose_y = best[1], best[2]
    box = (
        max(0, min(x, int(eye_cx) - 30)),
        max(0, y - 10),
        min(width, max(x + bw, int(nose_x) + 16)),
        min(height, int(nose_y + 1.4 * max(24.0, nose_y - eye_cy))),
    )
    return box, Point(nose_x, nose_y, 0.72), Point(eye_cx, eye_cy, 0.74), eye_box, facing


def _cartoon_profile(rgba: np.ndarray, gray: np.ndarray) -> tuple[int, Point, Point, Point, tuple[int, int, int, int], Point] | None:
    """Profile plate with hair behind the skull. The nose is the side nearer the eye."""
    if int(rgba[..., 3].min()) >= 250:
        return None
    visible = rgba[..., 3] > 12
    if int(visible.sum()) < 80:
        return None
    height, width = gray.shape
    eroded = cv2.erode(visible.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    dark = visible & eroded & (gray < 72)
    count, _labels, stats, centres = cv2.connectedComponentsWithStats(dark.astype(np.uint8), 8)
    vx0, vy0, vx1, vy1 = content_bbox(visible)
    face_h = max(1, vy1 - vy0)
    face_w = max(1, vx1 - vx0)
    blobs: list[tuple[int, float, float, tuple[int, int, int, int]]] = []
    for index in range(1, count):
        area = int(stats[index][4])
        if area < 10 or area > max(90, int(0.012 * visible.sum())):
            continue
        x, y, w, h = (int(stats[index][i]) for i in range(4))
        if w > 0.18 * face_w or h > 0.16 * face_h:
            continue
        cx, cy = float(centres[index][0]), float(centres[index][1])
        if cy < vy0 + 0.22 * face_h or cy > vy0 + 0.64 * face_h:
            continue
        blobs.append((area, cx, cy, (x, y, x + w, y + h)))
    if not blobs:
        return None
    blobs.sort(key=lambda row: (-row[0], row[2], row[1]))
    _area, eye_x, eye_y, _raw_box = blobs[0]

    band0 = int(np.clip(eye_y + 6, 0, height - 1))
    band1 = int(np.clip(eye_y + 0.18 * face_h, band0 + 1, height))
    lefts: list[int] = []
    rights: list[int] = []
    for y in range(band0, band1):
        xs = np.nonzero(visible[y])[0]
        if xs.size:
            lefts.append(int(xs.min()))
            rights.append(int(xs.max()))
    if not lefts:
        return None
    facing = -1 if (eye_x - float(np.median(lefts))) <= (float(np.median(rights)) - eye_x) else 1

    best = None
    # Hair makes the plate tall. The nose sits a short way under the eye, not at the neck.
    nose_limit = min(height, int(eye_y + 0.48 * max(24.0, vy1 - eye_y)))
    for y in range(band0, max(band0 + 1, nose_limit)):
        xs = np.nonzero(visible[y])[0]
        if xs.size == 0:
            continue
        edge = int(xs.min() if facing < 0 else xs.max())
        score = -edge if facing < 0 else edge
        if best is None or score > best[0]:
            best = (score, edge, y)
    if best is None:
        return None
    nose = Point(float(best[1]), float(best[2]), 0.72)

    mouth_x = nose.x - facing * 18.0
    mouth_y = nose.y + 0.22 * max(12.0, nose.y - eye_y)
    best_m = None
    y_a = int(nose.y + 6)
    # A short nose-to-eye span still has to reach the lip line under the nose.
    y_b = int(min(height - 1, eye_y + 0.62 * max(24.0, vy1 - eye_y)))
    reach = max(14, int(0.045 * face_w))
    for y in range(max(0, y_a), min(height, max(y_a + 1, y_b))):
        xs = np.nonzero(visible[y])[0]
        if xs.size < 6:
            continue
        edge = int(xs.min() if facing < 0 else xs.max())
        if facing < 0:
            xa, xb = edge + 3, min(width, edge + reach)
        else:
            xa, xb = max(0, edge - reach), max(0, edge - 2)
        if xb - xa < 3:
            continue
        sl = gray[y, xa:xb]
        tone = float(sl.min())
        if best_m is None or tone < best_m[0]:
            best_m = (tone, float(xa + int(np.argmin(sl))), float(y))
    if best_m is not None and best_m[0] <= 175:
        mouth_x, mouth_y = best_m[1], best_m[2]
    chin_drop = max(0.48 * max(12.0, nose.y - eye_y), 0.14 * max(24.0, vy1 - eye_y))
    chin_y = min(float(height - 1), mouth_y + chin_drop)
    chin_x = mouth_x - facing * 8.0
    chin_row = int(np.clip(chin_y, 0, height - 1))
    chin_xs = np.nonzero(visible[chin_row])[0]
    if chin_xs.size:
        edge = int(chin_xs.min() if facing < 0 else chin_xs.max())
        chin_x = float(edge - facing * 10)
    chin = Point(float(chin_x), float(chin_y), 0.66)
    half = max(6.0, 0.025 * face_w)
    eye_box = (
        int(eye_x - half),
        int(eye_y - half * 0.7),
        int(eye_x + half),
        int(eye_y + half * 0.7),
    )
    return facing, nose, chin, Point(eye_x, eye_y, 0.76), eye_box, Point(mouth_x, mouth_y, 0.66)


def detect_fallback(rgba: np.ndarray, view: str) -> FaceLandmarks:
    rgb = _composite_rgb(rgba)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    visible = content_mask(rgba)
    face = _skin_mask(rgb, visible)
    region = face if face.mean() > 0.02 else visible
    box = content_bbox(region)
    photo_profile = None
    if view == "profile" and int(rgba[..., 3].min()) >= 250 and (box[2] - box[0]) > 0.85 * rgba.shape[1]:
        photo_profile = _opaque_profile(rgb, gray)
        if photo_profile is not None:
            box = photo_profile[0]
            region = np.zeros_like(region)
            region[box[1]:box[3], box[0]:box[2]] = True
    cartoon_profile = None
    if view == "profile" and photo_profile is None:
        cartoon_profile = _cartoon_profile(rgba, gray)
    haar = None if photo_profile is not None or cartoon_profile is not None else haar_face_box(rgb, view)
    if haar is not None:
        hx0, hy0, hx1, hy1 = haar
        # Keep the Haar box when it sits inside the plate; it ignores hair and clothes.
        if (hx1 - hx0) >= 32 and (hy1 - hy0) >= 32:
            box = (
                max(box[0], hx0 - 8),
                max(box[1], hy0 - 8),
                min(box[2], hx1 + 8),
                min(box[3], hy1 + 8),
            )
            region_box = np.zeros_like(region)
            region_box[box[1]:box[3], box[0]:box[2]] = region[box[1]:box[3], box[0]:box[2]]
            if region_box.any():
                region = region_box
    x0, y0, x1, y1 = box
    height, width = gray.shape
    eyes = _find_eyes(rgb, gray, region, box, view)
    facing = _profile_facing(region, box) if view == "profile" else (-1 if view == "three_quarter_left" else 1 if view == "three_quarter_right" else 0)
    if photo_profile is not None:
        _box, nose, eye_pt, eye_box, facing = photo_profile
        eyes = [(eye_box, (eye_pt.x, eye_pt.y))]
        span = max(24.0, nose.y - eye_pt.y)
        chin = Point(nose.x - facing * 0.10 * span, nose.y + 1.25 * span, 0.62)
    elif cartoon_profile is not None:
        facing, nose, chin, eye_pt, eye_box, mouth_pt = cartoon_profile
        eyes = [(eye_box, (eye_pt.x, eye_pt.y))]
        box = content_bbox(visible)
        x0, y0, x1, y1 = box
    elif view == "profile":
        nose, chin = _nose_chin_profile(region, box, facing if facing != 0 else -1)
    else:
        nose = _nose_front(gray, face, eyes, box, view)
        # Chin: lowest skin/content row under the nose, near the axis.
        chin_y = float(y1 - 1)
        chin_x = float(nose.x)
        axis_x = int(np.clip(nose.x, 0, width - 1))
        for y in range(y1 - 1, int(nose.y) + 4, -1):
            xs = np.nonzero((face if face.any() else visible)[y])[0]
            near = xs[np.abs(xs - axis_x) < 0.28 * max(1, x1 - x0)]
            if near.size >= 4:
                chin_y = float(y)
                chin_x = float((near[0] + near[-1]) / 2.0)
                break
        chin = Point(chin_x, chin_y, 0.65)
    if cartoon_profile is not None:
        mouth_c = cartoon_profile[5]
        half = max(6.0, 0.04 * max(1, box[2] - box[0]))
        mouth_l = Point(mouth_c.x - half, mouth_c.y, mouth_c.confidence)
        mouth_r = Point(mouth_c.x + half, mouth_c.y, mouth_c.confidence)
        empty = False
    else:
        mouth_l, mouth_r, mouth_c, empty = _mouth(gray, rgb, nose, chin, box, view, facing if facing != 0 else -1)
    confidence = 0.58
    if not eyes:
        # Geometric guess so the caller still gets a full record.
        eye_y = y0 + 0.38 * (y1 - y0)
        if view == "profile":
            ex = nose.x - (facing if facing != 0 else -1) * 0.16 * (x1 - x0)
            half = 0.05 * (x1 - x0)
            eyes = [((int(ex - half), int(eye_y - half / 2), int(ex + half), int(eye_y + half / 2)), (ex, eye_y))]
        else:
            sep = 0.16 * (x1 - x0)
            mid = (x0 + x1) / 2.0
            half_w, half_h = 0.06 * (x1 - x0), 0.03 * (y1 - y0)
            eyes = [
                ((int(mid - sep - half_w), int(eye_y - half_h), int(mid - sep + half_w), int(eye_y + half_h)), (mid - sep, eye_y)),
                ((int(mid + sep - half_w), int(eye_y - half_h), int(mid + sep + half_w), int(eye_y + half_h)), (mid + sep, eye_y)),
            ]
        confidence = 0.42
    eyes_sorted = sorted(eyes, key=lambda row: row[0][0])
    if view == "profile":
        box_e, pupil = eyes_sorted[0]
        visible_side = "left" if (box_e[0] + box_e[2]) / 2.0 < (x0 + x1) / 2.0 else "right"
        hidden_side = "right" if visible_side == "left" else "left"
        vis = _eye_from_box(box_e, pupil, visible_side, confidence, True)
        hid_box = (box_e[0], box_e[1], box_e[2], box_e[3])
        hid = _eye_from_box(hid_box, pupil, hidden_side, 0.2, False)
        left_eye, right_eye = (vis, hid) if visible_side == "left" else (hid, vis)
        brow_c, brow_chain = _brow_above(gray, face, box_e, box)
        vis_b = Brow(visible_side, brow_c, brow_chain, True)
        hid_b = Brow(hidden_side, Point(brow_c.x, brow_c.y, 0.2), brow_chain, False)
        left_brow, right_brow = (vis_b, hid_b) if visible_side == "left" else (hid_b, vis_b)
    else:
        if len(eyes_sorted) == 1:
            eyes_sorted = eyes_sorted + eyes_sorted
        left_eye = _eye_from_box(eyes_sorted[0][0], eyes_sorted[0][1], "left", confidence)
        right_eye = _eye_from_box(eyes_sorted[1][0], eyes_sorted[1][1], "right", confidence)
        lb_c, lb_chain = _brow_above(gray, face, eyes_sorted[0][0], box)
        rb_c, rb_chain = _brow_above(gray, face, eyes_sorted[1][0], box)
        left_brow = Brow("left", lb_c, lb_chain)
        right_brow = Brow("right", rb_c, rb_chain)
    axis_x = float(nose.x)
    if view == "profile":
        visible_eye = left_eye if left_eye.visible else right_eye
        axis_x = float(visible_eye.center.x)
    forehead = Point(axis_x, float(y0 + 0.08 * (y1 - y0)), 0.5)
    return FaceLandmarks(
        view=view,
        width=width,
        height=height,
        left_eye=left_eye,
        right_eye=right_eye,
        left_brow=left_brow,
        right_brow=right_brow,
        nose_tip=nose,
        mouth_left=mouth_l,
        mouth_right=mouth_r,
        mouth_center=mouth_c,
        chin=chin,
        axis=(forehead, chin),
        head_width=float(x1 - x0),
        head_height=float(y1 - y0),
        confidence=confidence,
        backend="line_color_fallback",
        mouth_empty=empty,
    )


def haar_face_box(rgb: np.ndarray, view: str) -> tuple[int, int, int, int] | None:
    """OpenCV Haar cascade, a second open detector when the mesh misses."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    min_side = max(64, int(0.14 * min(gray.shape)))
    cascade_name = "haarcascade_profileface.xml" if view == "profile" else "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + cascade_name)
    found: list[tuple[int, int, int, int]] = []
    if not cascade.empty():
        faces = cascade.detectMultiScale(gray, 1.08, 4, minSize=(min_side, min_side))
        found.extend((int(x), int(y), int(x + w), int(y + h)) for x, y, w, h in faces)
        if view == "profile":
            flipped = cascade.detectMultiScale(cv2.flip(gray, 1), 1.08, 4, minSize=(min_side, min_side))
            width = gray.shape[1]
            found.extend((int(width - (x + w)), int(y), int(width - x), int(y + h)) for x, y, w, h in flipped)
    if not found:
        frontal = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = frontal.detectMultiScale(gray, 1.08, 4, minSize=(min_side, min_side))
        found.extend((int(x), int(y), int(x + w), int(y + h)) for x, y, w, h in faces)
    if not found:
        return None
    # Prefer a box in the upper two-thirds: clothes and frames fire lower down.
    upper = [box for box in found if (box[1] + box[3]) / 2.0 < gray.shape[0] * 0.72]
    pool = upper or found
    return max(pool, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]))
