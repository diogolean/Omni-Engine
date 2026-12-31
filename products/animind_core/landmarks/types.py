"""Pixel landmarks for one face. Every coordinate is in the source image."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

VIEWS = ("front", "three_quarter_left", "three_quarter_right", "profile")
VIEW_ALIASES = {
    "front": "front",
    "left": "three_quarter_left",
    "three-quarter": "three_quarter_left",
    "three_quarter": "three_quarter_left",
    "three_quarter_left": "three_quarter_left",
    "three-quarter-left": "three_quarter_left",
    "right": "three_quarter_right",
    "three-quarter-right": "three_quarter_right",
    "three_quarter_right": "three_quarter_right",
    "profile": "profile",
}


def normalize_view(view: str | None) -> str:
    """Map pack ids (``left``, ``right``) onto the matrix view names."""
    key = str(view or "front").strip().lower().replace(" ", "_")
    found = VIEW_ALIASES.get(key)
    if found is None:
        raise ValueError(f"unknown view {view!r}; expected one of {', '.join(VIEWS)}")
    return found


@dataclass(frozen=True, slots=True)
class Point:
    x: float
    y: float
    confidence: float = 1.0

    def as_xy(self) -> tuple[float, float]:
        return (float(self.x), float(self.y))

    def as_int(self) -> tuple[int, int]:
        return (int(round(self.x)), int(round(self.y)))

    def to_dict(self) -> dict[str, Any]:
        return {"x": round(self.x, 2), "y": round(self.y, 2), "confidence": round(self.confidence, 3)}


@dataclass(frozen=True, slots=True)
class Eye:
    """One eye. ``side`` is screen-left or screen-right. Contour runs clockwise from the inner canthus."""

    side: str
    center: Point
    pupil: Point
    contour: tuple[tuple[int, int], ...]
    visible: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "side": self.side,
            "center": self.center.to_dict(),
            "pupil": self.pupil.to_dict(),
            "contour": [list(p) for p in self.contour],
            "visible": self.visible,
        }


@dataclass(frozen=True, slots=True)
class Brow:
    side: str
    center: Point
    contour: tuple[tuple[int, int], ...]
    visible: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "side": self.side,
            "center": self.center.to_dict(),
            "contour": [list(p) for p in self.contour],
            "visible": self.visible,
        }


@dataclass(frozen=True, slots=True)
class FaceLandmarks:
    """``detect`` result. Distances are pixels of the image that was passed in."""

    view: str
    width: int
    height: int
    left_eye: Eye
    right_eye: Eye
    left_brow: Brow
    right_brow: Brow
    nose_tip: Point
    mouth_left: Point
    mouth_right: Point
    mouth_center: Point
    chin: Point
    axis: tuple[Point, Point]
    head_width: float
    head_height: float
    confidence: float
    backend: str
    mouth_empty: bool = False
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["axis"] = [self.axis[0].to_dict(), self.axis[1].to_dict()]
        payload["left_eye"] = self.left_eye.to_dict()
        payload["right_eye"] = self.right_eye.to_dict()
        payload["left_brow"] = self.left_brow.to_dict()
        payload["right_brow"] = self.right_brow.to_dict()
        for key in (
            "nose_tip", "mouth_left", "mouth_right", "mouth_center", "chin",
        ):
            payload[key] = getattr(self, key).to_dict()
        payload["head_width"] = round(self.head_width, 2)
        payload["head_height"] = round(self.head_height, 2)
        payload["confidence"] = round(self.confidence, 3)
        return payload
