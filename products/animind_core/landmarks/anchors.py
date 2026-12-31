"""Anchor provider the matrix can call. This module does not write a puppet pack.

``mouthAnchor``, ``eyeAnchor`` and ``browAnchor`` take either a ``FaceLandmarks``
record or the raw image plus a view. Pixel coordinates match ``detect``.
"""
from __future__ import annotations

from typing import Any

from .detect import ImageLike, detect
from .types import FaceLandmarks

# Same share the matrix uses: mouth seat sits 37.5% of the way from nose tip to chin.
MOUTH_NOSE_CHIN = 0.375


def _marks(source: FaceLandmarks | ImageLike, view: str | None) -> FaceLandmarks:
    if isinstance(source, FaceLandmarks):
        return source
    return detect(source, view or "front")


def mouthAnchor(source: FaceLandmarks | ImageLike, view: str | None = None) -> dict[str, Any]:
    """Mouth seat for one view.

    ``seat`` is on the nose-tip column, 37.5% of the way to the chin. A profile
    keeps the seat behind the nose tip, on the mouth centre. ``center`` is the
    detected mouth, or the empty mouth area when a moustache covers the lips.
    """
    marks = _marks(source, view)
    span = max(1.0, marks.chin.y - marks.nose_tip.y)
    seat_y = marks.nose_tip.y + MOUTH_NOSE_CHIN * span
    seat_x = marks.nose_tip.x
    if marks.view == "profile":
        seat_x = marks.mouth_center.x
        seat_y = marks.mouth_center.y
    elif marks.mouth_empty:
        seat_x = marks.nose_tip.x if marks.view == "front" else marks.mouth_center.x
        seat_y = max(seat_y, marks.mouth_center.y)
    return {
        "x": round(seat_x, 2),
        "y": round(seat_y, 2),
        "center": [round(marks.mouth_center.x, 2), round(marks.mouth_center.y, 2)],
        "left": [round(marks.mouth_left.x, 2), round(marks.mouth_left.y, 2)],
        "right": [round(marks.mouth_right.x, 2), round(marks.mouth_right.y, 2)],
        "nose": [round(marks.nose_tip.x, 2), round(marks.nose_tip.y, 2)],
        "chin": [round(marks.chin.x, 2), round(marks.chin.y, 2)],
        "seat": [round(seat_x, 2), round(seat_y, 2)],
        "width": round(marks.head_width, 2),
        "empty": bool(marks.mouth_empty),
        "confidence": round(min(marks.mouth_center.confidence, marks.nose_tip.confidence), 3),
        "view": marks.view,
        "backend": marks.backend,
    }


def eyeAnchor(source: FaceLandmarks | ImageLike, view: str | None = None) -> dict[str, Any]:
    """Screen-left and screen-right eyes: centre, pupil, contour, confidence."""
    marks = _marks(source, view)

    def pack(eye) -> dict[str, Any]:
        return {
            "center": [round(eye.center.x, 2), round(eye.center.y, 2)],
            "pupil": [round(eye.pupil.x, 2), round(eye.pupil.y, 2)],
            "contour": [list(p) for p in eye.contour],
            "visible": eye.visible,
            "confidence": round(eye.center.confidence, 3),
        }

    return {
        "left": pack(marks.left_eye),
        "right": pack(marks.right_eye),
        "confidence": round(marks.confidence, 3),
        "view": marks.view,
        "backend": marks.backend,
    }


def browAnchor(source: FaceLandmarks | ImageLike, view: str | None = None) -> dict[str, Any]:
    """Screen-left and screen-right brows: centre, contour, confidence."""
    marks = _marks(source, view)

    def pack(brow) -> dict[str, Any]:
        return {
            "center": [round(brow.center.x, 2), round(brow.center.y, 2)],
            "contour": [list(p) for p in brow.contour],
            "visible": brow.visible,
            "confidence": round(brow.center.confidence, 3),
        }

    return {
        "left": pack(marks.left_brow),
        "right": pack(marks.right_brow),
        "confidence": round(marks.confidence, 3),
        "view": marks.view,
        "backend": marks.backend,
    }
