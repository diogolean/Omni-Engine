"""MediaPipe Face Landmarker on CPU. The Tasks model stays outside git."""
from __future__ import annotations

import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from .types import Brow, Eye, FaceLandmarks, Point

_FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# Face Landmarker indices. Left/right here are the subject's; we sort to screen order later.
_RIGHT_EYE = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
_LEFT_EYE = (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398)
_RIGHT_IRIS = (468, 469, 470, 471, 472)
_LEFT_IRIS = (473, 474, 475, 476, 477)
_RIGHT_BROW = (70, 63, 105, 66, 107, 55, 65, 52, 53, 46)
_LEFT_BROW = (300, 293, 334, 296, 336, 285, 295, 282, 283, 276)
_MOUTH_LEFT = 61
_MOUTH_RIGHT = 291
_MOUTH_TOP = 13
_MOUTH_BOTTOM = 14
_NOSE = 1
_CHIN = 152
_FOREHEAD = 10

_landmarker = None


def face_landmarker_model_path() -> Path:
    override = (os.getenv("MEDIAPIPE_FACE_LANDMARKER_TASK") or "").strip()
    if override:
        return Path(override).expanduser()
    # Keep the download inside the repo scratch tree. outputs/ is gitignored.
    root = Path(__file__).resolve().parents[3]
    return root / "outputs" / "animind" / "_tmp" / "face_landmarker.task"


def ensure_face_landmarker_model() -> Path | None:
    path = face_landmarker_model_path()
    if path.is_file() and path.stat().st_size > 100_000:
        return path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".task.part")
        with urllib.request.urlopen(_FACE_LANDMARKER_URL, timeout=60) as response:  # noqa: S310 — pinned Google model URL
            tmp.write_bytes(response.read())
        tmp.replace(path)
    except (OSError, urllib.error.URLError, TimeoutError, ValueError):
        return None
    return path if path.is_file() else None


def _landmarker_handle():
    global _landmarker
    if _landmarker is not None:
        return _landmarker
    try:
        from mediapipe.tasks.python import vision  # noqa: PLC0415
        from mediapipe.tasks.python.core import base_options as base_options_lib  # noqa: PLC0415
    except (ImportError, OSError):
        return None
    if not hasattr(vision, "FaceLandmarker"):
        return None
    model = ensure_face_landmarker_model()
    if model is None:
        return None
    options = vision.FaceLandmarkerOptions(
        base_options=base_options_lib.BaseOptions(
            model_asset_path=str(model),
            delegate=base_options_lib.BaseOptions.Delegate.CPU,
        ),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3,
        min_tracking_confidence=0.3,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    try:
        _landmarker = vision.FaceLandmarker.create_from_options(options)
    except (RuntimeError, ValueError, OSError):
        return None
    return _landmarker


def _xy(points: list[Any], index: int, width: int, height: int) -> tuple[float, float]:
    point = points[index]
    return (float(point.x) * width, float(point.y) * height)


def _chain(points: list[Any], indices: tuple[int, ...], width: int, height: int) -> tuple[tuple[int, int], ...]:
    out = []
    for index in indices:
        if index >= len(points):
            continue
        x, y = _xy(points, index, width, height)
        out.append((int(round(x)), int(round(y))))
    return tuple(out)


def _mean(points: list[Any], indices: tuple[int, ...], width: int, height: int) -> tuple[float, float]:
    selected = [index for index in indices if index < len(points)]
    xs = [_xy(points, index, width, height)[0] for index in selected]
    ys = [_xy(points, index, width, height)[1] for index in selected]
    return (float(np.mean(xs)), float(np.mean(ys)))


def _eye(
    points: list[Any],
    contour_idx: tuple[int, ...],
    iris_idx: tuple[int, ...],
    width: int,
    height: int,
    side: str,
    confidence: float,
) -> Eye:
    contour = _chain(points, contour_idx, width, height)
    if len(points) > max(iris_idx) and iris_idx:
        pupil_xy = _xy(points, iris_idx[0], width, height)
        center_xy = _mean(points, iris_idx, width, height)
    else:
        center_xy = _mean(points, contour_idx, width, height)
        pupil_xy = center_xy
    if contour:
        xs = [p[0] for p in contour]
        ys = [p[1] for p in contour]
        center_xy = ((min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0)
    return Eye(
        side=side,
        center=Point(center_xy[0], center_xy[1], confidence),
        pupil=Point(pupil_xy[0], pupil_xy[1], confidence),
        contour=contour,
        visible=True,
    )


def detect_mesh(rgb: np.ndarray, view: str) -> FaceLandmarks | None:
    """Run Face Landmarker on an RGB uint8 image. ``None`` when no face is found."""
    handle = _landmarker_handle()
    if handle is None:
        return None
    try:
        import mediapipe as mp  # noqa: PLC0415
    except ImportError:
        return None
    height, width = rgb.shape[:2]
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    try:
        result = handle.detect(image)
    except (RuntimeError, ValueError):
        return None
    faces = getattr(result, "face_landmarks", None) or []
    if not faces or len(faces[0]) < 468:
        return None
    points = list(faces[0])
    confidence = 0.92
    eye_a = _eye(points, _RIGHT_EYE, _RIGHT_IRIS, width, height, "left", confidence)
    eye_b = _eye(points, _LEFT_EYE, _LEFT_IRIS, width, height, "right", confidence)
    left_eye, right_eye = (eye_a, eye_b) if eye_a.center.x <= eye_b.center.x else (eye_b, eye_a)
    brow_a = Brow("left", Point(*_mean(points, _RIGHT_BROW, width, height), confidence), _chain(points, _RIGHT_BROW, width, height))
    brow_b = Brow("right", Point(*_mean(points, _LEFT_BROW, width, height), confidence), _chain(points, _LEFT_BROW, width, height))
    left_brow, right_brow = (brow_a, brow_b) if brow_a.center.x <= brow_b.center.x else (brow_b, brow_a)
    if view == "profile":
        # Keep the eye nearer the nose as the visible one.
        nose_x, _nose_y = _xy(points, _NOSE, width, height)
        if abs(left_eye.center.x - nose_x) > abs(right_eye.center.x - nose_x):
            left_eye = Eye(left_eye.side, left_eye.center, left_eye.pupil, left_eye.contour, visible=False)
            left_brow = Brow(left_brow.side, left_brow.center, left_brow.contour, visible=False)
        else:
            right_eye = Eye(right_eye.side, right_eye.center, right_eye.pupil, right_eye.contour, visible=False)
            right_brow = Brow(right_brow.side, right_brow.center, right_brow.contour, visible=False)
    mouth_l = _xy(points, _MOUTH_LEFT, width, height)
    mouth_r = _xy(points, _MOUTH_RIGHT, width, height)
    mouth_top = _xy(points, _MOUTH_TOP, width, height)
    mouth_bot = _xy(points, _MOUTH_BOTTOM, width, height)
    mouth_c = ((mouth_top[0] + mouth_bot[0]) / 2.0, (mouth_top[1] + mouth_bot[1]) / 2.0)
    nose = _xy(points, _NOSE, width, height)
    chin = _xy(points, _CHIN, width, height)
    forehead = _xy(points, _FOREHEAD, width, height)
    xs = [point.x * width for point in points]
    ys = [point.y * height for point in points]
    return FaceLandmarks(
        view=view,
        width=width,
        height=height,
        left_eye=left_eye,
        right_eye=right_eye,
        left_brow=left_brow,
        right_brow=right_brow,
        nose_tip=Point(nose[0], nose[1], confidence),
        mouth_left=Point(min(mouth_l[0], mouth_r[0]), mouth_l[1] if mouth_l[0] <= mouth_r[0] else mouth_r[1], confidence),
        mouth_right=Point(max(mouth_l[0], mouth_r[0]), mouth_r[1] if mouth_r[0] >= mouth_l[0] else mouth_l[1], confidence),
        mouth_center=Point(mouth_c[0], mouth_c[1], confidence),
        chin=Point(chin[0], chin[1], confidence),
        axis=(Point(forehead[0], forehead[1], confidence), Point(chin[0], chin[1], confidence)),
        head_width=float(max(xs) - min(xs)),
        head_height=float(max(ys) - min(ys)),
        confidence=confidence,
        backend="mediapipe_face_landmarker",
        mouth_empty=False,
    )
