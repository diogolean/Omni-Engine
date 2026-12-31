"""Draw one cell of the matrix from the contract. No other table is read."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from PIL import Image, ImageChops

from . import contract
from .pack import Sprite, View

BACKDROP = (118, 128, 142, 255)
# Clear skin kept between the posed brow and the eye opening, share of F.
BROW_CLEAR = 0.015


@dataclass(frozen=True)
class Placed:
    image: Image.Image
    x: int
    y: int


def pose_brow(sprite: Sprite, side: str, brow: contract.Brow, face_px: float, ceiling: float | None, floor: float | None) -> Placed:
    """The brow moved by the recipe, kept under the hairline and over the eye. Never stretched."""
    box = sprite.box
    part = sprite.image.crop((box[0] - sprite.x, box[1] - sprite.y, box[2] - sprite.x, box[3] - sprite.y))
    turn = -brow.inner_drop if side == "left" else brow.inner_drop
    turned = part.rotate(turn, Image.Resampling.BICUBIC, expand=True) if turn else part
    x = (box[0] + box[2]) / 2 - turned.width / 2
    y = (box[1] + box[3]) / 2 - brow.raise_ * face_px - turned.height / 2
    if floor is not None:
        y = min(y, max(floor - turned.height, box[1] + (part.height - turned.height) / 2 - contract.LIMITS.brow_raise * face_px))
    if ceiling is not None:
        y = max(y, min(ceiling, box[1]))
    return Placed(turned, int(round(x)), int(round(y)))


class Compositor:
    """Cells of one view inside ``box`` (canvas pixels)."""

    def __init__(self, view: View, box: tuple[int, int, int, int] | None = None, backdrop: tuple[int, int, int, int] = BACKDROP):
        self.view = view
        self.box = box or (0, 0, *view.size)
        self.backdrop = backdrop

    def _put(self, canvas: Image.Image, image: Image.Image, x: int, y: int) -> None:
        x, y = x - self.box[0], y - self.box[1]
        crop = (max(0, -x), max(0, -y), min(image.width, canvas.width - x), min(image.height, canvas.height - y))
        if crop[2] > crop[0] and crop[3] > crop[1]:
            canvas.alpha_composite(image if crop == (0, 0, *image.size) else image.crop(crop), (max(0, x), max(0, y)))

    @cached_property
    def base(self) -> Image.Image:
        canvas = Image.new("RGBA", (self.box[2] - self.box[0], self.box[3] - self.box[1]), self.backdrop)
        for name in ("torso", "neck", "head"):
            layer = self.view.layer(name)
            if layer:
                self._put(canvas, layer.image, layer.x, layer.y)
        return canvas

    def eyes(self, lid: str, gaze: tuple[float, float]) -> list[Placed]:
        view, placed = self.view, []
        if lid != "closed":
            white, iris, socket = (view.layer(name) for name in contract.TRACKING_EYE_LAYERS)
            if white and iris and socket:
                placed.append(Placed(white.image, white.x, white.y))
                shift = (view.document.get("eyeRig") or {}).get("maxShift") or (0.0, 0.0)
                moved = Image.new("RGBA", socket.image.size, (0, 0, 0, 0))
                moved.paste(iris.image, (round(iris.x - socket.x + gaze[0] * shift[0]), round(iris.y - socket.y + gaze[1] * shift[1])))
                moved.putalpha(ImageChops.multiply(moved.getchannel("A"), socket.image.getchannel("A")))
                placed.append(Placed(moved, socket.x, socket.y))
            elif eyes := view.layer("eyes"):
                placed.append(Placed(eyes.image, eyes.x, eyes.y))
        shut = view.layer({"half": "eyes_half", "closed": "eyes_closed"}.get(lid, ""))
        if shut:
            placed.append(Placed(shut.image, shut.x, shut.y))
        return placed

    @cached_property
    def _brow_room(self) -> tuple[float | None, list[float | None]]:
        face = self.view.face
        if face is None:
            return None, [None, None]
        tops = [box[1] - BROW_CLEAR * face.height for box in face.eyes]
        floors = [tops[0], tops[-1]] if tops else [None, None]
        forehead = (self.view.document.get("humanEyes") or {}).get("forehead")
        return (float(forehead[1]) if forehead else None), floors

    def brows(self, expression: str) -> dict[str, Placed]:
        recipe, face = contract.expression(expression), self.view.face
        unit = face.height if face else 0.0
        ceiling, floors = self._brow_room
        found: dict[str, Placed] = {}
        for index, side in enumerate(("left", "right")):
            layer = self.view.layer(f"brow_{side}")
            if layer:
                # A resting brow that already sits on the lid is art, not a pose to correct.
                floor = floors[index]
                floor = None if floor is None else max(floor, layer.box[3])
                found[side] = pose_brow(layer, side, getattr(recipe, side), unit, ceiling, floor)
        return found

    def cell(self, mouth: str = "X", lid: str | None = None, expression: str = "neutral", gaze: tuple[float, float] | None = None) -> Image.Image:
        """``lid=None`` uses the expression's own lid. ``mouth='rest'`` uses its resting mouth."""
        recipe = contract.expression(expression)
        canvas = self.base.copy()
        for part in self.eyes(lid or recipe.lids, recipe.gaze if gaze is None else gaze):
            self._put(canvas, part.image, part.x, part.y)
        for part in self.brows(expression).values():
            self._put(canvas, part.image, part.x, part.y)
        sprite = self.view.mouth(recipe.mouth if mouth == "rest" else mouth) or (self.view.mouth("X") if mouth == "rest" else None)
        if sprite:
            self._put(canvas, sprite.image, sprite.x, sprite.y)
        moustache = self.view.layer("mustache")
        if moustache:
            self._put(canvas, moustache.image, moustache.x, moustache.y)
        else:
            # A moustache painted on the head stays in front of the mouth.
            from . import gates  # noqa: PLC0415

            cover = gates.mustache_mask(self.view)
            if cover.any():
                head = self.view.head_canvas
                x0, y0, x1, y1 = self.box
                patch = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
                patch[cover[y0:y1, x0:x1]] = head[y0:y1, x0:x1][cover[y0:y1, x0:x1]]
                self._put(canvas, Image.fromarray(patch, "RGBA"), x0, y0)
        return canvas


def ink(part: Placed, size: tuple[int, int]) -> np.ndarray:
    """Canvas mask of the drawn pixels of a placed part."""
    return Sprite(part.image, part.x, part.y).mask(size)


def face_box(view: View, pad: float = 0.0) -> tuple[int, int, int, int]:
    """Brow to chin, the part a mouth, lid or brow change can touch."""
    face = view.face
    if face is None:
        return (0, 0, *view.size)
    unit = face.height
    middle = face.eye_mid if face.mouth is None else (face.eye_mid + face.mouth[0]) / 2
    return (
        max(0, int(middle - (0.95 + pad) * unit)), max(0, int(face.eye_line - (0.60 + pad) * unit)),
        min(view.size[0], int(middle + (0.95 + pad) * unit)), min(view.size[1], int(face.chin + (0.12 + pad) * unit)),
    )
