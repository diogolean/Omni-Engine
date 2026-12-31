"""Draw detected points on a copy of the source image. Used by tests and review dumps."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from .detect import ImageLike, as_rgba
from .types import FaceLandmarks


def draw_overlay(image: ImageLike, marks: FaceLandmarks) -> Image.Image:
    rgba = as_rgba(image)
    canvas = Image.fromarray(rgba).convert("RGB")
    draw = ImageDraw.Draw(canvas)

    def dot(point, colour, r=4):
        x, y = point.x, point.y
        draw.ellipse((x - r, y - r, x + r, y + r), outline=colour, width=2)

    def chain(points, colour):
        if len(points) >= 2:
            draw.line(list(points) + [points[0]], fill=colour, width=2)

    chain(marks.left_eye.contour, (40, 180, 255))
    chain(marks.right_eye.contour, (40, 180, 255))
    if marks.left_brow.contour:
        draw.line(list(marks.left_brow.contour), fill=(255, 220, 40), width=2)
    if marks.right_brow.contour:
        draw.line(list(marks.right_brow.contour), fill=(255, 220, 40), width=2)
    dot(marks.left_eye.center, (40, 180, 255), 4)
    dot(marks.right_eye.center, (40, 180, 255), 4)
    dot(marks.left_brow.center, (255, 220, 40), 3)
    dot(marks.right_brow.center, (255, 220, 40), 3)
    dot(marks.left_eye.pupil, (255, 40, 40), 3)
    dot(marks.right_eye.pupil, (255, 40, 40), 3)
    dot(marks.nose_tip, (255, 80, 40), 4)
    dot(marks.chin, (255, 160, 40), 4)
    dot(marks.mouth_left, (220, 40, 220), 3)
    dot(marks.mouth_right, (220, 40, 220), 3)
    dot(marks.mouth_center, (220, 40, 220), 4)
    draw.line(
        [(marks.axis[0].x, marks.axis[0].y), (marks.axis[1].x, marks.axis[1].y)],
        fill=(80, 255, 120),
        width=2,
    )
    return canvas


def save_overlay(image: ImageLike, marks: FaceLandmarks, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    draw_overlay(image, marks).save(path)
    return path
