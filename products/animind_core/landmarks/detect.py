"""``detect(image_rgba, view)``: pixel landmarks for photos, cartoons, and charges."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from .fallback import content_bbox, content_mask, detect_fallback, haar_face_box
from .mesh import detect_mesh
from .types import Brow, Eye, FaceLandmarks, Point, normalize_view

cv2.setNumThreads(1)

ImageLike = np.ndarray | Image.Image


def as_rgba(image: ImageLike) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGBA"), dtype=np.uint8)
    array = np.asarray(image)
    if array.ndim == 2:
        rgb = np.stack([array, array, array], axis=2)
        alpha = np.full(array.shape, 255, dtype=np.uint8)
        return np.concatenate((rgb.astype(np.uint8), alpha[..., None]), axis=2)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError("image_rgba must be HxWx3 or HxWx4")
    if array.shape[2] == 3:
        alpha = np.full((*array.shape[:2], 1), 255, dtype=np.uint8)
        array = np.concatenate((array.astype(np.uint8), alpha), axis=2)
    return array.astype(np.uint8)


def _composite_rgb(rgba: np.ndarray) -> np.ndarray:
    """MediaPipe sees a mid-grey plate, not black showing through transparency."""
    alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    rgb = rgba[..., :3].astype(np.float32)
    grey = np.full_like(rgb, 168.0)
    out = rgb * alpha + grey * (1.0 - alpha)
    return np.clip(out, 0, 255).astype(np.uint8)


def _plausible(marks: FaceLandmarks) -> bool:
    if marks.head_width < 8 or marks.head_height < 8:
        return False
    if marks.mouth_center.y <= marks.nose_tip.y - 2:
        return False
    if marks.chin.y <= marks.nose_tip.y:
        return False
    eye_y = (marks.left_eye.center.y + marks.right_eye.center.y) / 2.0
    if eye_y >= marks.nose_tip.y + 4:
        return False
    if marks.view != "profile":
        if abs(marks.left_eye.center.y - marks.right_eye.center.y) > 0.18 * marks.head_height:
            return False
        if marks.right_eye.center.x - marks.left_eye.center.x < 0.08 * marks.head_width:
            return False
    return True


def _blank_pupil(rgb: np.ndarray, eye: Eye) -> Eye:
    if not eye.contour:
        return eye
    xs = [p[0] for p in eye.contour]
    ys = [p[1] for p in eye.contour]
    x0, x1 = max(0, min(xs)), min(rgb.shape[1], max(xs) + 1)
    y0, y1 = max(0, min(ys)), min(rgb.shape[0], max(ys) + 1)
    crop = rgb[y0:y1, x0:x1]
    if crop.size == 0:
        return eye
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    if float(gray.mean()) > 190 and float(gray.std()) < 28:
        # Charge eyes are blank ovals. The pupil sits at the eye centre.
        return Eye(eye.side, eye.center, Point(eye.center.x, eye.center.y, eye.center.confidence), eye.contour, eye.visible)
    return eye


def _mustache_bottom(rgb: np.ndarray, marks: FaceLandmarks) -> float | None:
    """White or grey cartoon moustache under the nose.

    Drawn hair is bright and weakly saturated; the chin skin below it is warmer.
    A photographic moustache is grey or dark, so the mesh mouth stays.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    eye_y = (marks.left_eye.center.y + marks.right_eye.center.y) / 2.0
    cy = int(np.clip((eye_y + marks.nose_tip.y) / 2.0, 0, gray.shape[0] - 1))
    cx = int(np.clip(marks.nose_tip.x + 0.16 * marks.head_width, 0, gray.shape[1] - 1))
    cheek_sat = float(np.median(hsv[max(0, cy - 5):cy + 6, max(0, cx - 5):cx + 6, 1]))
    if cheek_sat < 28:
        return None
    span = max(8.0, marks.chin.y - marks.nose_tip.y)
    y_a = int(marks.nose_tip.y + 3)
    y_b = int(min(gray.shape[0] - 1, marks.nose_tip.y + 0.58 * span))
    half = max(6, int(0.14 * marks.head_width))
    x0 = int(max(0, marks.nose_tip.x - half))
    x1 = int(min(gray.shape[1], marks.nose_tip.x + half))
    if y_b <= y_a + 6 or x1 <= x0:
        return None
    tone = np.median(gray[y_a:y_b, x0:x1], axis=1)
    sat = np.median(hsv[y_a:y_b, x0:x1, 1], axis=1)
    hair = (sat < 36) & (tone > 150)
    # First run under the nose. A pale chin farther down is not the moustache.
    start = None
    end = None
    for index, flag in enumerate(hair):
        if flag and start is None and index <= int(0.48 * len(hair)):
            start = index
        if start is not None and flag:
            end = index
        elif start is not None and not flag:
            break
    if start is None or end is None or end - start < 3:
        return None
    if end + 2 >= len(hair):
        return None
    below_sat = float(np.median(sat[end + 1:min(len(sat), end + 8)]))
    below_tone = float(np.median(tone[end + 1:min(len(tone), end + 8)]))
    hair_tone = float(np.median(tone[start:end + 1]))
    if below_sat < 42 and below_tone > hair_tone - 16:
        return None
    return float(y_a + end)


def _mouth_on_mustache(rgb: np.ndarray, marks: FaceLandmarks, mustache: float) -> bool:
    del rgb
    return marks.mouth_center.y <= mustache + 0.06 * max(8.0, marks.chin.y - marks.nose_tip.y)


def _shift_mouth(marks: FaceLandmarks, dy: float, empty: bool) -> FaceLandmarks:
    def move(point: Point) -> Point:
        return Point(point.x, point.y + dy, point.confidence)

    return FaceLandmarks(
        view=marks.view,
        width=marks.width,
        height=marks.height,
        left_eye=marks.left_eye,
        right_eye=marks.right_eye,
        left_brow=marks.left_brow,
        right_brow=marks.right_brow,
        nose_tip=marks.nose_tip,
        mouth_left=move(marks.mouth_left),
        mouth_right=move(marks.mouth_right),
        mouth_center=move(marks.mouth_center),
        chin=marks.chin,
        axis=marks.axis,
        head_width=marks.head_width,
        head_height=marks.head_height,
        confidence=marks.confidence,
        backend=marks.backend,
        mouth_empty=empty or marks.mouth_empty,
        extras=marks.extras,
    )


def _refine(rgba: np.ndarray, rgb: np.ndarray, marks: FaceLandmarks) -> FaceLandmarks:
    left = _blank_pupil(rgb, marks.left_eye)
    right = _blank_pupil(rgb, marks.right_eye)
    marks = FaceLandmarks(
        view=marks.view, width=marks.width, height=marks.height,
        left_eye=left, right_eye=right, left_brow=marks.left_brow, right_brow=marks.right_brow,
        nose_tip=marks.nose_tip, mouth_left=marks.mouth_left, mouth_right=marks.mouth_right,
        mouth_center=marks.mouth_center, chin=marks.chin, axis=marks.axis,
        head_width=marks.head_width, head_height=marks.head_height,
        confidence=marks.confidence, backend=marks.backend, mouth_empty=marks.mouth_empty,
        extras=marks.extras,
    )
    mustache = _mustache_bottom(rgb, marks)
    if mustache is not None and _mouth_on_mustache(rgb, marks, mustache):
        # Empty mouth area sits on the chin skin under the moustache.
        target = mustache + 0.38 * max(8.0, marks.chin.y - mustache)
        target = min(marks.chin.y - 4, target)
        dy = target - marks.mouth_center.y
        if dy > 1:
            marks = _shift_mouth(marks, dy, empty=True)
    # Head box from visible pixels, not hair spikes alone: keep mesh size if it is tighter.
    mask = content_mask(rgba)
    x0, y0, x1, y1 = content_bbox(mask)
    extras = dict(marks.extras)
    extras["contentBox"] = [x0, y0, x1, y1]
    return FaceLandmarks(
        view=marks.view, width=marks.width, height=marks.height,
        left_eye=marks.left_eye, right_eye=marks.right_eye,
        left_brow=marks.left_brow, right_brow=marks.right_brow,
        nose_tip=marks.nose_tip, mouth_left=marks.mouth_left, mouth_right=marks.mouth_right,
        mouth_center=marks.mouth_center, chin=marks.chin, axis=marks.axis,
        head_width=marks.head_width, head_height=marks.head_height,
        confidence=marks.confidence, backend=marks.backend, mouth_empty=marks.mouth_empty,
        extras=extras,
    )


def _try_mesh(rgba: np.ndarray, view: str) -> FaceLandmarks | None:
    rgb = _composite_rgb(rgba)
    found = detect_mesh(rgb, view)
    if found is not None and _plausible(found):
        return found
    mask = content_mask(rgba)
    x0, y0, x1, y1 = content_bbox(mask)
    pad = 8
    xa, ya = max(0, x0 - pad), max(0, y0 - pad)
    xb, yb = min(rgba.shape[1], x1 + pad), min(rgba.shape[0], y1 + pad)
    if xb - xa >= 32 and yb - ya >= 32 and (xa, ya, xb, yb) != (0, 0, rgba.shape[1], rgba.shape[0]):
        crop = rgb[ya:yb, xa:xb]
        cropped = detect_mesh(crop, view)
        if cropped is not None:
            shifted = _shift_all(cropped, xa, ya, rgba.shape[1], rgba.shape[0], view)
            if _plausible(shifted):
                return shifted
    haar = haar_face_box(rgb, view)
    if haar is not None:
        hx0, hy0, hx1, hy1 = haar
        pad_x = max(48, int(0.35 * (hx1 - hx0)))
        pad_y = max(48, int(0.45 * (hy1 - hy0)))
        xa, ya = max(0, hx0 - pad_x), max(0, hy0 - pad_y)
        xb, yb = min(rgb.shape[1], hx1 + pad_x), min(rgb.shape[0], hy1 + pad_y)
        cropped = detect_mesh(rgb[ya:yb, xa:xb], view)
        if cropped is not None:
            shifted = _shift_all(cropped, xa, ya, rgba.shape[1], rgba.shape[0], view)
            if _plausible(shifted):
                return shifted
    return found if found is not None and _plausible(found) else None


def _shift_point(point: Point, dx: float, dy: float) -> Point:
    return Point(point.x + dx, point.y + dy, point.confidence)


def _shift_eye(eye: Eye, dx: float, dy: float) -> Eye:
    contour = tuple((int(round(x + dx)), int(round(y + dy))) for x, y in eye.contour)
    return Eye(eye.side, _shift_point(eye.center, dx, dy), _shift_point(eye.pupil, dx, dy), contour, eye.visible)


def _shift_brow(brow: Brow, dx: float, dy: float) -> Brow:
    contour = tuple((int(round(x + dx)), int(round(y + dy))) for x, y in brow.contour)
    return Brow(brow.side, _shift_point(brow.center, dx, dy), contour, brow.visible)


def _shift_all(marks: FaceLandmarks, dx: float, dy: float, width: int, height: int, view: str) -> FaceLandmarks:
    return FaceLandmarks(
        view=view, width=width, height=height,
        left_eye=_shift_eye(marks.left_eye, dx, dy),
        right_eye=_shift_eye(marks.right_eye, dx, dy),
        left_brow=_shift_brow(marks.left_brow, dx, dy),
        right_brow=_shift_brow(marks.right_brow, dx, dy),
        nose_tip=_shift_point(marks.nose_tip, dx, dy),
        mouth_left=_shift_point(marks.mouth_left, dx, dy),
        mouth_right=_shift_point(marks.mouth_right, dx, dy),
        mouth_center=_shift_point(marks.mouth_center, dx, dy),
        chin=_shift_point(marks.chin, dx, dy),
        axis=(_shift_point(marks.axis[0], dx, dy), _shift_point(marks.axis[1], dx, dy)),
        head_width=marks.head_width, head_height=marks.head_height,
        confidence=marks.confidence, backend=marks.backend, mouth_empty=marks.mouth_empty,
        extras=marks.extras,
    )


def detect(image_rgba: ImageLike, view: str = "front") -> FaceLandmarks:
    """Return pixel landmarks for ``image_rgba``.

    ``view`` is ``front``, ``three_quarter_left``, ``three_quarter_right`` or ``profile``.
    Pack ids ``left`` and ``right`` are accepted. The same pixels always yield the same points.
    MediaPipe Face Landmarker runs first on CPU. Cartoons, charges, hair over the face, and
    profiles that the mesh misses go through a line-and-colour fallback, with an OpenCV Haar
    cascade as a second open detector for the crop.
    """
    view_name = normalize_view(view)
    rgba = as_rgba(image_rgba)
    rgb = _composite_rgb(rgba)
    mesh = _try_mesh(rgba, view_name)
    if mesh is not None and mesh.confidence >= 0.5 and _plausible(mesh):
        # A profile mesh that puts both eyes on one side of a turned head is still usable.
        return _refine(rgba, rgb, mesh)
    fallback = detect_fallback(rgba, view_name)
    return _refine(rgba, rgb, fallback)


def detect_dict(image_rgba: ImageLike, view: str = "front") -> dict[str, Any]:
    return detect(image_rgba, view).to_dict()
