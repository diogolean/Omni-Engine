"""Anime face landmarks, 28 points, CPU. Optional: missing weights fall back."""
from __future__ import annotations

import os
from typing import Any

import numpy as np

from .types import Brow, Eye, FaceLandmarks, Point

_detector = None
_failed = False

# hysts 28-point layout.
_LEFT_BROW = (5, 6, 7)
_RIGHT_BROW = (8, 9, 10)
_LEFT_EYE = (11, 12, 13, 14, 15, 16)
_RIGHT_EYE = (17, 18, 19, 20, 21, 22)
_NOSE = 23
_MOUTH = (24, 25, 26, 27)


def _handle():
    global _detector, _failed
    if _failed:
        return None
    if _detector is not None:
        return _detector
    try:
        import torch
        from anime_face_detector import create_detector
    except ImportError:
        _failed = True
        return None
    torch.set_num_threads(1)
    cache = (os.getenv("ANIMIND_ANIME_CACHE") or "").strip()
    if cache:
        os.environ.setdefault("HF_HOME", cache)
    try:
        _detector = create_detector("yolov3", device="cpu")
    except (OSError, RuntimeError, ValueError):
        _failed = True
        return None
    return _detector


def _mean(kps: np.ndarray, indices: tuple[int, ...]) -> tuple[float, float, float]:
    pts = kps[list(indices)]
    return float(pts[:, 0].mean()), float(pts[:, 1].mean()), float(pts[:, 2].mean())


def _eye(kps: np.ndarray, indices: tuple[int, ...], side: str) -> Eye:
    x, y, conf = _mean(kps, indices)
    contour = tuple((int(round(kps[i, 0])), int(round(kps[i, 1]))) for i in indices)
    return Eye(side, Point(x, y, conf), Point(x, y, conf), contour, visible=conf >= 0.25)


def _brow(kps: np.ndarray, indices: tuple[int, ...], side: str) -> Brow:
    x, y, conf = _mean(kps, indices)
    contour = tuple((int(round(kps[i, 0])), int(round(kps[i, 1]))) for i in indices)
    return Brow(side, Point(x, y, conf), contour, visible=conf >= 0.25)


def detect_anime(rgb: np.ndarray, view: str) -> FaceLandmarks | None:
    """Return 28-point anime landmarks, or None when the detector finds no face."""
    handle = _handle()
    if handle is None:
        return None
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    try:
        preds: list[dict[str, Any]] = handle(bgr)
    except (RuntimeError, ValueError, OSError):
        return None
    if not preds:
        return None
    best = max(preds, key=lambda pred: float(pred["bbox"][4]))
    if float(best["bbox"][4]) < 0.35:
        return None
    kps = np.asarray(best["keypoints"], dtype=np.float32)
    if kps.shape[0] < 28:
        return None
    height, width = rgb.shape[:2]
    left_eye = _eye(kps, _LEFT_EYE, "left")
    right_eye = _eye(kps, _RIGHT_EYE, "right")
    if left_eye.center.x > right_eye.center.x:
        left_eye, right_eye = (
            Eye("left", right_eye.center, right_eye.pupil, right_eye.contour, right_eye.visible),
            Eye("right", left_eye.center, left_eye.pupil, left_eye.contour, left_eye.visible),
        )
    left_brow = _brow(kps, _LEFT_BROW, "left")
    right_brow = _brow(kps, _RIGHT_BROW, "right")
    if left_brow.center.x > right_brow.center.x:
        left_brow, right_brow = (
            Brow("left", right_brow.center, right_brow.contour, right_brow.visible),
            Brow("right", left_brow.center, left_brow.contour, left_brow.visible),
        )
    nose = Point(float(kps[_NOSE, 0]), float(kps[_NOSE, 1]), float(kps[_NOSE, 2]))
    mouth_pts = kps[list(_MOUTH)]
    mouth_c = Point(float(mouth_pts[:, 0].mean()), float(mouth_pts[:, 1].mean()), float(mouth_pts[:, 2].mean()))
    order = np.argsort(mouth_pts[:, 0])
    mouth_l = Point(float(mouth_pts[order[0], 0]), float(mouth_pts[order[0], 1]), float(mouth_pts[order[0], 2]))
    mouth_r = Point(float(mouth_pts[order[-1], 0]), float(mouth_pts[order[-1], 1]), float(mouth_pts[order[-1], 2]))
    eye_y = (left_eye.center.y + right_eye.center.y) / 2.0
    chin_y = mouth_c.y + max(12.0, mouth_c.y - nose.y) * 0.85
    chin = Point(mouth_c.x, min(height - 1.0, chin_y), 0.45)
    box = best["bbox"]
    conf = float(np.clip(kps[:, 2].mean(), 0.0, 1.0))
    if view == "profile":
        conf *= 0.5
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
        axis=(Point((left_eye.center.x + right_eye.center.x) / 2.0, eye_y - 20, conf), chin),
        head_width=float(max(8.0, box[2] - box[0])),
        head_height=float(max(8.0, box[3] - box[1])),
        confidence=conf,
        backend="anime_face_detector",
    )
