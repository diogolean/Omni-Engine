"""``detect(image_rgba, view)``: pixel landmarks for photos, cartoons, and charges."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from .anime import detect_anime
from .fallback import content_bbox, content_mask, detect_fallback, haar_face_box
from .mesh import detect_mesh
from .refine import candidate_score, refine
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

    MediaPipe Face Landmarker and the anime 28-point detector both run on CPU when
    they are installed. The winner is the candidate whose refined points pass the
    face geometry with the higher confidence. A line-and-colour fallback covers a
    profile or a plate both models miss. No paid API is called.
    """
    view_name = normalize_view(view)
    rgba = as_rgba(image_rgba)
    rgb = _composite_rgb(rgba)
    candidates: list[FaceLandmarks] = []
    mesh = _try_mesh(rgba, view_name)
    if mesh is not None and _plausible(mesh):
        candidates.append(refine(rgba, rgb, mesh))
    anime = None if view_name == "profile" else detect_anime(rgb, view_name)
    if anime is not None and anime.confidence >= 0.45:
        candidates.append(refine(rgba, rgb, anime))
    if view_name == "profile" or not candidates or max(candidate_score(item) for item in candidates) < 1.0:
        candidates.append(refine(rgba, rgb, detect_fallback(rgba, view_name)))
    chosen = max(candidates, key=candidate_score)
    return chosen


def detect_dict(image_rgba: ImageLike, view: str = "front") -> dict[str, Any]:
    return detect(image_rgba, view).to_dict()
