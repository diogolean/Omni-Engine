"""One acting matrix for every filed puppet.

The character page on the site composes a puppet from its files: one view, one lid
state, one mouth, the iris moved inside its socket. ``ActorView.face`` composes the
same picture from the same files, layer for layer. ``Performance`` decides from the
script alone which view, gaze, lids, brows and head pose the puppet holds at ``t``.
The voice only picks the mouth, so talking cannot move the head.

A pack is read in either layout: the site's (``puppet.json`` + ``layers/<view>``) or
this core's (``views/<view>/view.json``). ``front`` must be a real front. A pack whose
front is a copy of its three-quarter view takes it from ``<id>_front`` beside it, and
has no front when that is missing too.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

from . import brow_draw, eye_control, eyes, look

_LOG = logging.getLogger("animind_core.puppet_actor")

VIEWS = ("front", "left", "right")
_SITE_VIEW = {"front": "front", "left": "three-quarter", "right": "three-quarter-right"}
BODY = ("body", "torso", "neck")
_EYES = ("eyes", "eye_white", "iris", "eye_socket")
_NEEDED = ("torso", "head", "eye_white", "iris", "eye_socket", "eyes_half", "eyes_closed")
_PAD = 24  # canvas px around the head parts, so a posed brow is never cut by the crop
_ALPHA = 32  # layer alpha that counts as drawn, as on the site
GAZE_TRAVEL = (8, 4)

MORPH_S = 0.68  # half of a view change: the silhouette walks while one painting stays on screen
LEAD_S = 0.34  # the eyes leave first
SLIDE_FRAMES = 6  # frames before the painting changes: features travel toward the turn
SETTLE_FRAMES = 5  # frames after the change: the new view settles, with a small overshoot
SLIDE_OF_FACE = 0.05  # of the face width
TILT_DEG = 2.40  # a few degrees of head turn, kept off the outline walk
EASE_S = 0.35  # brows, from one line's mood to the next
MAX_RAISE = 0.34  # of the brow's own height
BROW_CLEAR = 2  # canvas px kept between a brow and the eye opening
SILENT_S = 0.6  # a shorter pause keeps the rest mouth, so a smile does not flash between sentences
MOUTH_SQUASH = 0.80  # three-quarter mouths are this fraction of the front mouth width
MOUTH_FAR = 0.58  # far edge height, as a fraction of the near edge
MOUTH_RISE = 0.06  # far corner lifts by this fraction of the mouth height, along the turned cheek

# (raise, inner end down in degrees) for the viewer's left and right brow.
BROWS: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "neutral": ((0.0, 0.0), (0.0, 0.0)),
    "happy": ((0.18, -2.0), (0.18, -2.0)),
    "angry": ((-0.12, 9.0), (-0.12, 9.0)),
    "evil": ((-0.12, 11.0), (-0.12, 11.0)),
    "sad": ((0.12, -9.0), (0.12, -9.0)),
    "surprised": ((MAX_RAISE, -1.0), (MAX_RAISE, -1.0)),
    "thoughtful": ((0.26, -3.0), (-0.04, 3.0)),
    "mocking": ((-0.05, 4.0), (0.30, -3.0)),
    "perplexed": ((0.22, -5.0), (-0.06, 5.0)),
}
_EXPRESSION = {"evil": "angry", "mocking": "ironic", "perplexed": "thoughtful"}


@dataclass(frozen=True)
class Pose:
    """Everything a puppet shows in one frame. ``turn`` is a shift of the features, in canvas px."""

    view: str = "front"
    lids: str = "open"
    gaze: tuple[float, float] = (0.0, 0.0)
    viseme: str = "X"
    expression: str | None = None
    brows: tuple[tuple[float, float], tuple[float, float]] = BROWS["neutral"]
    rot: float = 0.0
    dx: float = 0.0
    dy: float = 0.0
    breath: float = 0.0
    turn: float = 0.0
    follow: float = 0.0  # collar and shoulder shift, continuous across the painting change
    tilt: float = 0.0  # extra head tilt of the turn, kept off the outline walk
    blend_from: str = ""  # outgoing view of a turn, empty when the view is held
    blend_to: str = ""  # incoming view of a turn
    blend: float = 0.0  # 0 = outgoing outline, 1 = incoming outline
    mouth: bool = True  # False draws the same head with the mouth left off, for the preserve gate


# ------------------------------------------------------------------ files


def _read(path: Path) -> dict[str, Any] | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _filed(folder: Path, doc: dict[str, Any] | None) -> bool:
    """A finished view: a head pivot, separable eyes, lids and every part on disk."""
    if not doc or not doc.get("headPivot") or not (doc.get("eyeRig") or {}).get("irises"):
        return False
    names = {layer.get("name") for layer in doc.get("layers") or []}
    parts = [*(doc.get("layers") or []), *(doc.get("visemes") or {}).values()]
    return set(_NEEDED) <= names and "X" in (doc.get("visemes") or {}) and all(
        (folder / str(part.get("url"))).is_file() for part in parts
    )


def _head_bytes(folder: Path) -> bytes:
    return (folder / "head.png").read_bytes()


def view_folders(skin: Path) -> dict[str, tuple[Path, dict[str, Any]]]:
    """``{view: (folder, document)}`` of a finished pack, or ``{}`` when it is not one."""
    skin = Path(skin)
    found: dict[str, tuple[Path, dict[str, Any]]] = {}
    site = (_read(skin / "puppet.json") or {}).get("views") if (skin / "layers").is_dir() else None
    for view in VIEWS:
        if isinstance(site, dict):
            folder, doc = skin / "layers" / _SITE_VIEW[view], site.get(_SITE_VIEW[view])
        else:
            folder = skin / "views" / view
            doc = _read(folder / "view.json")
        if _filed(folder, doc):
            found[view] = (folder, doc)
    if "left" not in found and "right" not in found:
        return {}
    if not _front_is_real(found):
        found.pop("front", None)
        folder = _front_beside(skin)
        doc = _read(folder / "view.json") if folder else None
        if folder and _filed(folder, doc) and _front_is_real({**found, "front": (folder, doc)}):
            found["front"] = (folder, doc)
        else:
            _LOG.warning("%s has no real front: views/front is a copy of a side view", skin.name)
    return found


def _front_is_real(found: dict[str, tuple[Path, dict[str, Any]]]) -> bool:
    if "front" not in found:
        return False
    head = _head_bytes(found["front"][0])
    return all(head != _head_bytes(found[side][0]) for side in ("left", "right") if side in found)


def _front_beside(skin: Path) -> Path | None:
    from . import objects  # noqa: PLC0415

    twin = skin.parent / f"{skin.name}_front"
    if not (twin / "views").is_dir():
        objects.restore(twin / "character.json")
    folder = twin / "views" / "front"
    return folder if folder.is_dir() else None


# ------------------------------------------------------------------ one view


def _premultiplied(image: Image.Image) -> np.ndarray:
    """RGBA bytes with the colour scaled by alpha, so a resample cannot bleed hidden pixels."""
    return cv2.cvtColor(np.asarray(image.convert("RGBA")), cv2.COLOR_RGBA2mRGBA)


def _straight(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_mRGBA2RGBA), "RGBA")


def _over(base: np.ndarray, top: np.ndarray) -> np.ndarray:
    """``top`` over ``base``, both premultiplied. Only the rows ``top`` touches are blended."""
    out = base.copy()
    rows = np.flatnonzero(top[..., 3].any(axis=1))
    if rows.size:
        part = slice(int(rows[0]), int(rows[-1]) + 1)
        rest = cv2.cvtColor(255 - top[part][..., 3], cv2.COLOR_GRAY2RGBA)
        rest[..., 3] = rest[..., 0]
        out[part] = cv2.add(top[part], cv2.multiply(base[part], rest, scale=1 / 255.0))
    return out


class ActorView:
    """The layers of one view at canvas scale."""

    def __init__(self, name: str, folder: Path, doc: dict[str, Any]) -> None:
        self.name, self.folder = name, folder
        self.canvas = (int(doc["canvas"]["w"]), int(doc["canvas"]["h"]))
        self.pivot = (float(doc["headPivot"][0]), float(doc["headPivot"][1]))
        irises = doc["eyeRig"]["irises"]
        self.eye_y = sum(float(iris[1]) for iris in irises) / len(irises)
        self.eye_x = sum(float(iris[0]) for iris in irises) / len(irises)

        def part(layer: dict[str, Any]) -> tuple[Image.Image, tuple[int, int]]:
            with Image.open(folder / str(layer["url"])) as image:
                loaded = image.convert("RGBA")
            size = (int(layer["w"]), int(layer["h"]))
            return (loaded if loaded.size == size else loaded.resize(size, Image.LANCZOS)), (int(layer["x"]), int(layer["y"]))

        self.parts = {str(layer["name"]): part(layer) for layer in doc["layers"]}
        self.depth = {str(layer["name"]): float(layer["z"]) for layer in doc["layers"]}
        self.mouths = {str(code): part(layer) for code, layer in doc["visemes"].items()}
        self.expressions = {str(mood): part(layer) for mood, layer in (doc.get("expressions") or {}).items()}
        self.mouth_depth = float(doc["visemes"]["X"]["z"])
        self.split_brows = {"brow_left", "brow_right"} <= set(self.parts)
        if self.split_brows and "brows" in self.parts:
            # The site draws the pair under each single brow. Folding it in keeps that picture
            # and leaves one brow a side to move.
            pair, (px, py) = self.parts["brows"]
            for side in ("brow_left", "brow_right"):
                single, (x, y) = self.parts[side]
                under = Image.new("RGBA", single.size, (0, 0, 0, 0))
                under.paste(pair, (px - x, py - y))
                under.alpha_composite(single)
                self.parts[side] = (under, (x, y))
        if self.split_brows and "head" in self.parts:
            self._repair_brow_skin()
        self.rest_brows = {
            side: self.parts[side] for side in ("brow_left", "brow_right") if side in self.parts
        }

        self._measure_box()
        head, (hx, hy) = self.parts["head"]
        ink = head.getchannel("A").point(lambda a: 255 if a > 128 else 0).getbbox() or (0, 0, *head.size)
        self.head_ink = (hx + ink[0], hy + ink[1], hx + ink[2], hy + ink[3])
        body = Image.new("RGBA", self.canvas, (0, 0, 0, 0))
        for part_name in sorted((n for n in self.parts if n in BODY), key=self.depth.__getitem__):
            image, xy = self.parts[part_name]
            body.alpha_composite(image, xy)
        self.body = _premultiplied(body)
        torso, (tx, _ty) = self.parts["torso"]
        self.body_x = (tx, tx + torso.width)
        self._load_eyes()
        self._brow_cache: dict[tuple[str, int, int], tuple[Image.Image, tuple[int, int]]] = {}
        # Set by ``Actor``: one scale and place for all views, so a turn does not resize the head.
        self.fit = (1.0, 0.0, 0.0)
        # Horizontal torso scale. Face fit matches the head; this matches the shoulders.
        self.body_sx = 1.0
        self.mouth_anchor: tuple[float, float] | None = None

    def _measure_box(self) -> None:
        borne = [p for n, p in self.parts.items() if n not in BODY] + [*self.mouths.values(), *self.expressions.values()]
        self.box = (
            max(0, min(xy[0] for _i, xy in borne) - _PAD), max(0, min(xy[1] for _i, xy in borne) - _PAD),
            min(self.canvas[0], max(xy[0] + i.width for i, xy in borne) + _PAD),
            min(self.canvas[1], max(xy[1] + i.height for i, xy in borne) + _PAD),
        )

    def _repair_brow_skin(self) -> None:
        """Paint the original brow with forehead skin before the brows are animated."""
        head, (hx, hy) = self.parts["head"]
        boxes = []
        stamps = []
        for side in ("brow_left", "brow_right"):
            image, (x, y) = self.parts[side]
            boxes.append((x - hx, y - hy, x - hx + image.width, y - hy + image.height))
            stamps.append((image, (x - hx, y - hy)))
        self.parts["head"] = (brow_draw.repair_stain(head, boxes, stamps), (hx, hy))
        for side in ("brow_left", "brow_right"):
            image, xy = self.parts[side]
            self.parts[side] = (brow_draw.drop_stain_skin(image), xy)

    # -------------------------------------------------------------- eyes
    def _load_eyes(self) -> None:
        socket, (sx, sy) = self.parts["eye_socket"]
        plate, (px, py) = self.parts["eye_white"]
        iris, (ix, iy) = self.parts["iris"]
        self.socket_xy = (sx, sy)
        self.socket_mask = np.asarray(socket.getchannel("A")) >= _ALPHA
        self.travel = eye_control.fit_travel(socket, iris, ix - sx, iy - sy, GAZE_TRAVEL) or (0, 0)
        height, width = self.socket_mask.shape
        opening = np.asarray(socket).astype(np.float32)
        opening[..., 3] = np.where(self.socket_mask, opening[..., 3], 0)
        plate_arr = np.asarray(plate).astype(np.float32)
        ys, xs = np.nonzero(self.socket_mask)
        qx, qy = xs - (px - sx), ys - (py - sy)
        inside = (qx >= 0) & (qy >= 0) & (qx < plate.width) & (qy < plate.height)
        opening[ys[inside], xs[inside], :3] = plate_arr[qy[inside], qx[inside], :3]

        disc = _iris_disc(np.asarray(iris))
        # The iris painted on the sclera at rest is cleared, or a moved one leaves a second pupil behind.
        rest = np.zeros((height, width), np.uint8)
        _paste(rest, cv2.dilate(disc[..., 3], _disc_kernel(2)), ix - sx, iy - sy)
        cover = np.where(rest >= _ALPHA, rest / 255.0, 0.0)[..., None]
        fill = np.array(eye_control._sclera_color(np.asarray(plate)), np.float32)
        opening[..., :3] = np.where(self.socket_mask[..., None], fill * cover + opening[..., :3] * (1 - cover), opening[..., :3])
        self.opening = opening
        # A padded copy, so an iris that starts outside the socket box still slides in.
        self._eye_cache: dict[tuple[int, int], Image.Image] = {}
        self._iris_wide = _premultiplied(
            _padded(Image.fromarray(disc), (ix - sx, iy - sy), (width, height), 16)
        ).astype(np.float32)

    def eye_image(self, gaze: tuple[float, float]) -> Image.Image:
        """Both eyes with the iris at ``gaze``, clipped to the openings. Sub-pixel, like the site."""
        dx = max(-1.0, min(1.0, gaze[0])) * self.travel[0]
        dy = max(-1.0, min(1.0, gaze[1])) * self.travel[1]
        key = (round(dx * 8), round(dy * 8))
        hit = self._eye_cache.get(key)
        if hit is not None:
            return hit
        height, width = self.socket_mask.shape
        moved = cv2.warpAffine(
            self._iris_wide, np.array([[1, 0, key[0] / 8], [0, 1, key[1] / 8]], np.float32),
            (self._iris_wide.shape[1], self._iris_wide.shape[0]), flags=cv2.INTER_LINEAR,
        )[16:16 + height, 16:16 + width]
        alpha = np.where((moved[..., 3:] >= _ALPHA) & self.socket_mask[..., None], moved[..., 3:] / 255.0, 0.0)
        out = self.opening.copy()
        colour = moved[..., :3] / np.maximum(moved[..., 3:] / 255.0, 1e-3)
        out[..., :3] = colour * alpha + out[..., :3] * (1 - alpha)
        image = Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8), "RGBA")
        if len(self._eye_cache) > 512:
            self._eye_cache.clear()
        self._eye_cache[key] = image
        return image

    # -------------------------------------------------------------- brows
    def brow_image(self, side: str, lift: float, angle: float) -> tuple[Image.Image, tuple[int, int]]:
        """One brow and its place, raised by ``lift`` of its height and tilted.

        It is moved whole. When the pose would touch the eye opening the brow goes up, never under the lid.
        """
        key = (side, round(lift * 200), round(angle * 10))
        hit = self._brow_cache.get(key)
        if hit is not None:
            return hit
        image, (x, y) = self.parts[side]
        if not key[1] and not key[2]:
            return image, (x, y)
        pad = 2 * _PAD
        room = _premultiplied(_padded(image, (0, 0), image.size, pad))
        ys, xs = np.nonzero(np.asarray(image.getchannel("A")) > 128)
        tall = int(ys.max() - ys.min() + 1)
        turn = -angle if side == "brow_left" else angle
        matrix = cv2.getRotationMatrix2D((pad + float(xs.mean()), pad + float(ys.mean())), turn, 1.0)
        matrix[1, 2] -= min(MAX_RAISE, lift) * tall
        size = (room.shape[1], room.shape[0])
        at = (x - pad, y - pad)
        posed = cv2.warpAffine(room, matrix, size, flags=cv2.INTER_LINEAR)
        rest_gap = min(float(BROW_CLEAR), self.brow_gap(np.asarray(image.getchannel("A")), (x, y)))
        short = math.ceil(rest_gap - self.brow_gap(posed[..., 3], at))
        if short > 0:
            matrix[1, 2] -= short
            posed = cv2.warpAffine(room, matrix, size, flags=cv2.INTER_LINEAR)
        if len(self._brow_cache) > 256:
            self._brow_cache.clear()
        self._brow_cache[key] = (_straight(posed), at)
        return self._brow_cache[key]

    def brow_gap(self, alpha: np.ndarray, at: tuple[int, int]) -> float:
        """Rows between the lowest ink of a brow drawn at ``at`` and the eye opening under it.

        Negative when they overlap, infinite when no opening is below.
        """
        height, width = self.socket_mask.shape
        ink = np.zeros((alpha.shape[0], width), np.uint8)
        _paste(ink, np.where(alpha > 96, 1, 0).astype(np.uint8), at[0] - self.socket_xy[0], 0)
        both = ink.any(axis=0) & self.socket_mask.any(axis=0)
        if not both.any():
            return float("inf")
        lowest = at[1] + ink.shape[0] - 1 - np.argmax(ink[::-1], axis=0)
        top = self.socket_xy[1] + np.argmax(self.socket_mask, axis=0)
        return float((top - lowest - 1)[both].min())

    # -------------------------------------------------------------- picture
    def _mouth_under_mustache(self, mouth: Image.Image, xy: tuple[int, int]) -> Image.Image:
        """The mouth stays under the moustache. A moustache pixel the mouth would darken is left as drawn."""
        if "mustache" not in self.parts:
            return mouth
        mustache, (mx, my) = self.parts["mustache"]
        cover = cv2.dilate(np.asarray(mustache.getchannel("A")), np.ones((3, 3), np.uint8))
        pixels = np.array(mouth)
        x0, y0 = xy
        y_a, y_b = max(0, my - y0), min(pixels.shape[0], my + cover.shape[0] - y0)
        x_a, x_b = max(0, mx - x0), min(pixels.shape[1], mx + cover.shape[1] - x0)
        if y_b > y_a and x_b > x_a:
            hidden = cover[y0 + y_a - my:y0 + y_b - my, x0 + x_a - mx:x0 + x_b - mx] > 0
            pixels[y_a:y_b, x_a:x_b, 3] = np.where(hidden, 0, pixels[y_a:y_b, x_a:x_b, 3])
        return Image.fromarray(pixels, "RGBA")

    def mouth(self, pose: Pose) -> tuple[Image.Image, tuple[int, int]]:
        if pose.expression and pose.expression in self.expressions:
            return self.expressions[pose.expression]
        return self.mouths.get(pose.viseme) or self.mouths["X"]

    def face(self, pose: Pose) -> np.ndarray:
        """The head and everything it carries, as filed, on the ``box`` crop. Premultiplied."""
        x0, y0, x1, y1 = self.box
        size = (x1 - x0, y1 - y0)
        crop = Image.new("RGBA", size, (0, 0, 0, 0))

        def put(target: Image.Image, image: Image.Image, xy: tuple[int, int]) -> None:
            brow_draw.paste(target, image, (xy[0] - x0, xy[1] - y0))

        order: list[tuple[float, str]] = []
        for name, depth in self.depth.items():
            if name in BODY or name in _EYES:
                continue
            if name in ("eyes_half", "eyes_closed") and pose.lids != name.removeprefix("eyes_"):
                continue
            if name == "brows" and self.split_brows:
                continue
            order.append((depth, name))
        order.append((self.mouth_depth, "mouth"))
        if pose.lids == "open":
            order.append((self.depth["eye_socket"], "eye_socket"))
        posed = any(any(brow) for brow in pose.brows)
        for _depth, name in sorted(order):
            if name == "mouth":
                if pose.mouth:
                    mouth, xy = self.mouth(pose)
                    put(crop, self._mouth_under_mustache(mouth, xy), xy)
            elif name == "eye_socket":
                put(crop, self.eye_image(pose.gaze), self.socket_xy)
            elif posed and name in ("brow_left", "brow_right"):
                put(crop, *self.brow_image(name, *pose.brows[0 if name == "brow_left" else 1]))
            else:
                put(crop, *self.parts[name])
        return _premultiplied(crop)


def _paste(dest: np.ndarray, source: np.ndarray, x: int, y: int) -> None:
    """Copy ``source`` onto ``dest`` at ``(x, y)``, dropping what falls outside."""
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(dest.shape[1], x + source.shape[1]), min(dest.shape[0], y + source.shape[0])
    if x1 > x0 and y1 > y0:
        dest[y0:y1, x0:x1] = source[y0 - y:y1 - y, x0 - x:x1 - x]


def _padded(image: Image.Image, xy: tuple[int, int], size: tuple[int, int], pad: int) -> Image.Image:
    out = Image.new("RGBA", (size[0] + 2 * pad, size[1] + 2 * pad), (0, 0, 0, 0))
    out.paste(image, (xy[0] + pad, xy[1] + pad))
    return out


def _disc_kernel(radius: int) -> np.ndarray:
    grid = np.arange(-radius, radius + 1)
    return ((grid[:, None] ** 2 + grid[None, :] ** 2) <= radius * radius).astype(np.uint8)


def _iris_disc(iris: np.ndarray) -> np.ndarray:
    """Drop the dark rectangle baked around an iris. The brown ring keeps the flood off the pupil."""
    out = iris.copy()
    r, g, b, a = (iris[..., c].astype(np.int16) for c in range(4))
    brown = (a > 200) & (r > 70) & (r < 210) & (g > 30) & (g < 150) & (b < 110) & (r > g + 15) & (r > b + 20)
    dark = (a >= _ALPHA) & ~brown & (r + g + b < 70)
    count, labels = cv2.connectedComponents(dark.astype(np.uint8), connectivity=4)
    if count > 1:
        rim = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))) - {0}
        out[np.isin(labels, list(rim)), 3] = 0
    return out


# ------------------------------------------------------------------ the puppet


def _ink_box(image: Image.Image, alpha: int = _ALPHA) -> tuple[int, int, int, int] | None:
    mask = image.getchannel("A").point(lambda value: 255 if value > alpha else 0)
    return mask.getbbox()


def _perspective_mouth(image: Image.Image, view: str) -> Image.Image:
    """Front mouth in three-quarter: the far side is shorter and lifts along the cheek."""
    drawn = image.convert("RGBA")
    ink = _ink_box(drawn)
    if ink is not None:
        drawn = drawn.crop(ink)
    src = np.asarray(drawn)
    height, width = src.shape[:2]
    pad = 8
    canvas = np.zeros((height + 2 * pad, width + 2 * pad, 4), np.uint8)
    canvas[pad:pad + height, pad:pad + width] = src
    inset = height * (1.0 - MOUTH_FAR) / 2.0
    rise = height * MOUTH_RISE
    if view == "left":
        corners = np.float32([
            [pad, pad],
            [pad + width, pad + inset - rise],
            [pad + width, pad + height - inset - rise],
            [pad, pad + height],
        ])
    else:
        corners = np.float32([
            [pad, pad + inset - rise],
            [pad + width, pad],
            [pad + width, pad + height],
            [pad, pad + height - inset - rise],
        ])
    source = np.float32([[pad, pad], [pad + width, pad], [pad + width, pad + height], [pad, pad + height]])
    matrix = cv2.getPerspectiveTransform(source, corners)
    premul = canvas.astype(np.float32)
    premul[..., :3] *= premul[..., 3:4] / 255.0
    warped = cv2.warpPerspective(premul, matrix, (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_LINEAR)
    alpha = warped[..., 3:4]
    rgb = np.divide(warped[..., :3], np.maximum(alpha / 255.0, 1e-6))
    out = np.dstack([np.clip(rgb, 0, 255), np.clip(warped[..., 3], 0, 255)]).astype(np.uint8)
    out[out[..., 3] < 8] = 0
    shaped = Image.fromarray(out, "RGBA")
    box = shaped.getchannel("A").point(lambda value: 255 if value > 8 else 0).getbbox()
    return shaped.crop(box) if box else shaped


def _painted_lip(side: ActorView, x0: int, x1: int) -> int | None:
    """Canvas row of the lip painted under the mustache, or None when the face has none."""
    if "head" not in side.parts or "mustache" not in side.parts or x1 - x0 < 8:
        return None
    head, (hx, hy) = side.parts["head"]
    mustache, (mx, my) = side.parts["mustache"]
    head_px = np.asarray(head)
    must_a = np.asarray(mustache.getchannel("A"))
    ink = np.where(must_a > _ALPHA)
    if ink[0].size == 0:
        return None
    must_bottom = my + int(ink[0].max())
    best: tuple[float, int] | None = None
    for y in range(must_bottom, must_bottom + 15):
        values = []
        for x in range(x0, x1):
            hy0, hx0 = y - hy, x - hx
            if not (0 <= hy0 < head_px.shape[0] and 0 <= hx0 < head_px.shape[1]):
                continue
            if head_px[hy0, hx0, 3] < 128:
                continue
            my0, mx0 = y - my, x - mx
            if 0 <= my0 < must_a.shape[0] and 0 <= mx0 < must_a.shape[1] and must_a[my0, mx0] > _ALPHA:
                continue
            values.append(float(head_px[hy0, hx0, :3].mean()))
        if len(values) < 8:
            continue
        lum = float(np.mean(values))
        if best is None or lum < best[0]:
            best = (lum, y)
    return None if best is None else best[1]


def _shape_mouths(
    front: ActorView,
    side: ActorView,
    view: str,
    store: dict[str, tuple[Image.Image, tuple[int, int]]],
    source: dict[str, tuple[Image.Image, tuple[int, int]]],
) -> None:
    """Replace a side mouth with the front drawing, sized and seated on the three-quarter face."""
    face = side.fit[0] / max(front.fit[0], 1e-6)
    mustache = side.parts.get("mustache")
    front_mustache = front.parts.get("mustache")
    for code, (side_image, side_xy) in list(store.items()):
        if code not in source:
            continue
        src, (front_x, front_y) = source[code]
        src_ink = _ink_box(src)
        side_ink = _ink_box(side_image)
        if src_ink is None or side_ink is None:
            continue
        warped = _perspective_mouth(src, view)
        warped_ink = _ink_box(warped, alpha=8)
        if warped_ink is None:
            continue
        target_w = MOUTH_SQUASH * (src_ink[2] - src_ink[0]) * front.fit[0] / max(side.fit[0], 1e-6)
        scale_x = target_w / max(1, warped_ink[2] - warped_ink[0])
        size = (max(1, int(round(warped.width * scale_x))), max(1, int(round(warped.height * face))))
        shaped = warped.resize(size, Image.Resampling.LANCZOS)
        pixels = np.array(shaped)
        pixels[pixels[..., 3] < 8] = 0
        shaped = Image.fromarray(pixels, "RGBA")
        ink = _ink_box(shaped, alpha=8)
        if ink is None:
            continue
        centre_x = side_xy[0] + (side_ink[0] + side_ink[2]) / 2.0
        centre_y = side_xy[1] + (side_ink[1] + side_ink[3]) / 2.0
        x = int(round(centre_x - (ink[0] + ink[2]) / 2.0))
        y = int(round(centre_y - (ink[1] + ink[3]) / 2.0))
        if mustache is not None and front_mustache is not None:
            must_image, (must_x, must_y) = mustache
            front_must, (front_must_x, front_must_y) = front_mustache
            must_ink = _ink_box(must_image)
            front_must_ink = _ink_box(front_must)
            front_mouth_ink = _ink_box(src)
            if must_ink and front_must_ink and front_mouth_ink:
                overhang = ((front_y + front_mouth_ink[3]) - (front_must_y + front_must_ink[3])) * face
                need_bottom = must_y + must_ink[3] + overhang
                if y + ink[3] < need_bottom:
                    y = int(round(need_bottom - ink[3]))
        # A short closed mouth sits on the lip painted under the mustache. A taller viseme already covers it.
        if ink[3] - ink[1] <= 12:
            lip = _painted_lip(side, x + ink[0], x + ink[2])
            if lip is not None and not (y + ink[1] <= lip <= y + ink[3]):
                y += lip - (y + ink[1] + y + ink[3]) // 2
        store[code] = (shaped, (x, y))


def _mouth_centre(sprite: Image.Image, xy: tuple[int, int]) -> tuple[float, float] | None:
    ink = _ink_box(sprite)
    if ink is None:
        return None
    return (xy[0] + (ink[0] + ink[2]) / 2.0, xy[1] + (ink[1] + ink[3]) / 2.0)


def _lock_mouth_anchor(
    store: dict[str, tuple[Image.Image, tuple[int, int]]],
    anchor: tuple[float, float] | None = None,
) -> tuple[float, float] | None:
    """Seat every viseme on one centre of this view."""
    if anchor is None:
        rest = store.get("X")
        if rest is None:
            return None
        anchor = _mouth_centre(*rest)
        if anchor is None:
            return None
    for code, (sprite, (x, y)) in list(store.items()):
        centre = _mouth_centre(sprite, (x, y))
        if centre is None:
            continue
        store[code] = (sprite, (int(round(x + anchor[0] - centre[0])), int(round(y + anchor[1] - centre[1]))))
    return anchor


class Actor:
    """Every view of one puppet, brought to one eye line, one face size and one torso width."""

    def __init__(self, views: dict[str, ActorView]) -> None:
        self.views = views
        reach = {name: max(1.0, view.pivot[1] - view.eye_y) for name, view in views.items()}
        mean = sum(reach.values()) / len(reach)
        self.eye_y = sum(view.eye_y for view in views.values()) / len(views)
        self.pivot_x = sum(view.pivot[0] for view in views.values()) / len(views)
        self.face_h = mean
        for name, view in views.items():
            scale = mean / reach[name]
            view.fit = (scale, self.pivot_x - view.pivot[0] * scale, self.eye_y - view.eye_y * scale)
        # Face reach alone left the front torso wider than the sides (fit 1.0596 vs 0.9726).
        widths = {name: self._torso_width(view) for name, view in views.items()}
        target = sum(widths.values()) / len(widths)
        for name, view in views.items():
            view.body_sx = target / max(1.0, widths[name])
        self._shape_side_mouths()
        first = next(iter(views.values()))
        self.canvas = first.canvas

    def _shape_side_mouths(self) -> None:
        """Three-quarter mouths keep the front lip and teeth, compressed and narrower on the far side."""
        front = self.views.get("front")
        if front is None:
            return
        front.mouth_anchor = _lock_mouth_anchor(front.mouths)
        _lock_mouth_anchor(front.expressions, front.mouth_anchor)
        for name in ("left", "right"):
            side = self.views.get(name)
            if side is None:
                continue
            _shape_mouths(front, side, name, side.mouths, front.mouths)
            _shape_mouths(front, side, name, side.expressions, front.expressions)
            side.mouth_anchor = _lock_mouth_anchor(side.mouths)
            _lock_mouth_anchor(side.expressions, side.mouth_anchor)
            side._measure_box()

    @staticmethod
    def _torso_width(view: ActorView) -> float:
        """Shoulder width in actor pixels, after the face fit and before the torso correction."""
        row = min(view.canvas[1] - 1, int(view.pivot[1] + 0.12 * view.canvas[1]))
        xs = np.flatnonzero(view.body[row, :, 3] > _ALPHA)
        if xs.size < 2:
            return 1.0
        return float(xs[-1] - xs[0] + 1) * view.fit[0]

    def look_x(self, view: str) -> float:
        """How far the eyes sit from the neck: the yaw of a drawn head, in canvas px."""
        drawn = self.views[view]
        return (drawn.eye_x - drawn.pivot[0]) * drawn.fit[0]

    def head_box(self, view: str) -> tuple[float, float, float, float]:
        scale, ox, oy = self.views[view].fit
        x0, y0, x1, y1 = self.views[view].head_ink
        return (x0 * scale + ox, y0 * scale + oy, x1 * scale + ox, y1 * scale + oy)

    def _matrices(self, view: ActorView, pose: Pose) -> tuple[np.ndarray, np.ndarray]:
        """(body, head) canvas -> actor space. The neck rides the breathing chest, so nothing slides."""
        scale, ox, oy = view.fit
        fit = np.array([[scale, 0, ox], [0, scale, oy], [0, 0, 1]], np.float64)
        floor = float(view.canvas[1])
        lungs = np.array([[1, 0, 0], [0, 1 + pose.breath, -floor * pose.breath], [0, 0, 1]], np.float64)
        px, py = view.pivot
        turn = np.vstack([cv2.getRotationMatrix2D((px, py), -pose.rot, 1.0), [0, 0, 1]])
        nod = np.array([[1, 0, pose.dx], [0, 1, pose.dy + (py - floor) * pose.breath], [0, 0, 1]], np.float64)
        # Squeeze or widen the torso around the neck, after the face fit, so the head stays put.
        fitted_x = px * scale + ox
        wide = np.array(
            [[view.body_sx, 0, fitted_x * (1.0 - view.body_sx)], [0, 1, 0], [0, 0, 1]], np.float64,
        )
        return wide @ fit @ lungs, fit @ nod @ turn

    def draw(
        self, pose: Pose, scale: float, origin: tuple[float, float], size: tuple[int, int],
    ) -> tuple[Image.Image, dict[str, Any]]:
        """The puppet on a transparent ``size`` image: actor space times ``scale``, moved to ``origin``.

        One resample from the art to the stage, at sub-pixel positions. Also returns where the
        head and the mouth landed.
        """
        if pose.blend_from and pose.blend_to and 0.0 < pose.blend < 1.0:
            puppet, info = self._draw_blend(pose, scale, origin, size)
        else:
            puppet, info = self._draw_view(pose, scale, origin, size)
        return brow_draw.clean_fringe(puppet), info

    def _draw_view(
        self, pose: Pose, scale: float, origin: tuple[float, float], size: tuple[int, int],
    ) -> tuple[Image.Image, dict[str, Any]]:
        view = self.views[pose.view]
        body_m, head_m = self._matrices(view, pose)
        place = np.array([[scale, 0, origin[0]], [0, scale, origin[1]], [0, 0, 1]], np.float64)
        x0, y0 = view.box[:2]
        crop = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], np.float64)
        face = view.face(pose)
        if pose.turn or pose.follow or pose.tilt:
            grid = self._turn_grid(view, pose.turn, pose.follow, scale, origin, size, pose.tilt)
            body = _remap(view.body, body_m, grid)
            head = _remap(face, head_m @ crop, grid)
        else:
            body = cv2.warpAffine(view.body, (place @ body_m)[:2], size, flags=cv2.INTER_LINEAR)
            head = cv2.warpAffine(face, (place @ head_m @ crop)[:2], size, flags=cv2.INTER_LINEAR)
        mouth, (mx, my) = view.mouth(pose)
        ink = mouth.getchannel("A").point(lambda a: 255 if a > 128 else 0).getbbox() or (0, 0, *mouth.size)
        anchor = getattr(view, "mouth_anchor", None)
        if anchor is None:
            anchor = (mx + (ink[0] + ink[2]) / 2.0, my + (ink[1] + ink[3]) / 2.0)
        stage_anchor = place @ head_m @ np.array([anchor[0], anchor[1], 1.0])
        info = {
            "head": _box(place @ head_m, view.head_ink),
            "mouth": _box(place @ head_m, (mx + ink[0], my + ink[1], mx + ink[2], my + ink[3])),
            "mouthAnchor": [round(float(stage_anchor[0]), 2), round(float(stage_anchor[1]), 2)],
            "pivot": [round(float(v), 3) for v in (place @ head_m @ np.array([*view.pivot, 1.0]))[:2]],
            "collar": [round(float(v), 3) for v in (place @ body_m @ np.array([*view.pivot, 1.0]))[:2]],
        }
        return _straight(_over(body, head)), info

    def _still_outline(self, pose: Pose) -> Pose:
        """The same cues, without the turn slide, the collar follow, or the turn tilt.

        Those move the face. The silhouette walk stays on the unturned outline, so a
        view change keeps the IoU the held paintings already had.
        """
        return Pose(
            view=pose.view, lids=pose.lids, gaze=pose.gaze, viseme=pose.viseme,
            expression=pose.expression, brows=pose.brows,
            rot=pose.rot, dx=pose.dx, dy=pose.dy, breath=pose.breath,
            mouth=pose.mouth,
        )

    def _outline_pair(
        self, pose: Pose, scale: float, origin: tuple[float, float], size: tuple[int, int],
    ) -> tuple[Image.Image, Image.Image]:
        """Outgoing and incoming outlines with the turn motion removed."""
        held = self._still_outline(Pose(
            view=pose.blend_from, lids=pose.lids, gaze=pose.gaze, viseme=pose.viseme,
            expression=pose.expression, brows=pose.brows, rot=pose.rot, dx=pose.dx, dy=pose.dy,
            breath=pose.breath, tilt=pose.tilt, mouth=True,
        ))
        incoming = self._still_outline(Pose(
            view=pose.blend_to, lids=pose.lids, gaze=pose.gaze, viseme=pose.viseme,
            expression=pose.expression, brows=pose.brows, rot=pose.rot, dx=pose.dx, dy=pose.dy,
            breath=pose.breath, tilt=pose.tilt, mouth=True,
        ))
        start, _info = self._draw_view(held, scale, origin, size)
        end, _info = self._draw_view(incoming, scale, origin, size)
        return start, end

    def _draw_blend(
        self, pose: Pose, scale: float, origin: tuple[float, float], size: tuple[int, int],
    ) -> tuple[Image.Image, dict[str, Any]]:
        """One painting only. The outline walks; the view itself changes on a single frame."""
        _start, _end, painted, info = self._turn_paint(pose, scale, origin, size)
        outline_start, outline_end = self._outline_pair(pose, scale, origin, size)
        chin = int(info["head"][3])
        warped = _warp_to_blend(
            np.asarray(painted), np.asarray(outline_start), np.asarray(outline_end),
            _outline_blend(pose.blend), chin,
        )
        return Image.fromarray(warped, "RGBA"), info

    def turn_pair(
        self, pose: Pose, scale: float, origin: tuple[float, float], size: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """The outgoing and incoming paintings, each warped to this frame's outline."""
        start, end, _painted, info = self._turn_paint(pose, scale, origin, size)
        outline_start, outline_end = self._outline_pair(pose, scale, origin, size)
        start_a, end_a = np.asarray(start), np.asarray(end)
        from_a, to_a = np.asarray(outline_start), np.asarray(outline_end)
        outline = _outline_blend(pose.blend)
        chin = int(info["head"][3])
        return (
            np.asarray(brow_draw.clean_fringe(Image.fromarray(_warp_to_blend(start_a, from_a, to_a, outline, chin), "RGBA"))),
            np.asarray(brow_draw.clean_fringe(Image.fromarray(_warp_to_blend(end_a, from_a, to_a, outline, chin), "RGBA"))),
        )

    def _turn_paint(
        self, pose: Pose, scale: float, origin: tuple[float, float], size: tuple[int, int],
    ) -> tuple[Image.Image, Image.Image, Image.Image, dict[str, Any]]:
        held = Pose(
            view=pose.blend_from, lids=pose.lids, gaze=pose.gaze, viseme=pose.viseme,
            expression=pose.expression, brows=pose.brows, rot=pose.rot, dx=pose.dx, dy=pose.dy,
            breath=pose.breath, turn=pose.turn, follow=pose.follow, tilt=pose.tilt, mouth=pose.mouth,
        )
        incoming = Pose(
            view=pose.blend_to, lids=pose.lids, gaze=pose.gaze, viseme=pose.viseme,
            expression=pose.expression, brows=pose.brows, rot=pose.rot, dx=pose.dx, dy=pose.dy,
            breath=pose.breath, turn=pose.turn, follow=pose.follow, tilt=pose.tilt, mouth=pose.mouth,
        )
        start, info_a = self._draw_view(held, scale, origin, size)
        end, info_b = self._draw_view(incoming, scale, origin, size)
        if pose.blend < 0.5:
            return start, end, start, info_a
        return start, end, end, info_b

    def _turn_grid(
        self, view: ActorView, turn: float, follow: float, scale: float, origin: tuple[float, float], size: tuple[int, int],
        tilt: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Actor-space sample points with the features slid toward the turn and the outline held."""
        xs = (np.arange(size[0], dtype=np.float32) - origin[0]) / scale
        ys = (np.arange(size[1], dtype=np.float32) - origin[1]) / scale
        fit = view.fit
        hx0, _y, hx1, _y1 = self.head_box(view.name)
        fitted_x = view.pivot[0] * fit[0] + fit[1]
        bx0, bx1 = (fitted_x + (v * fit[0] + fit[1] - fitted_x) * view.body_sx for v in view.body_x)

        def bulge(a: float, b: float) -> np.ndarray:
            u = np.clip((xs - (a + b) / 2) / max(1.0, (b - a) / 2), -1, 1)
            return (1 - u * u) ** 2

        neck = view.pivot[1] * fit[0] + fit[2]
        down = np.clip((ys - (neck - 0.25 * self.face_h)) / (0.5 * self.face_h), 0, 1)
        down = (down * down * (3 - 2 * down))[:, None]
        chin = view.head_ink[3] * fit[0] + fit[2]
        brow = min(view.parts[side][1][1] for side in ("brow_left", "brow_right") if side in view.parts)
        brow = brow * fit[0] + fit[2]
        # Hair above the brows stays. The slide is full from the brows through the mouth, and gone at the chin.
        crown = np.clip((ys - (brow - 36.0)) / 36.0, 0.0, 1.0)
        crown = (crown * crown * (3.0 - 2.0 * crown))[:, None]
        jaw = np.clip((chin - ys) / 80.0, 0.0, 1.0)
        jaw = (jaw * jaw * (3.0 - 2.0 * jaw))[:, None]
        hold = self._outline_hold(view, xs, ys)
        face = bulge(hx0, hx1)[None, :] * (1 - down) * jaw * crown * hold
        body = bulge(bx0, bx1)[None, :] * down
        shift = turn * face + follow * body
        # The side moving away compresses. The outline stays, because the bulge is zero there.
        mid = 0.5 * (hx0 + hx1)
        half = max(1.0, 0.5 * (hx1 - hx0))
        across = (xs - mid) / half
        sign = 1.0 if turn >= 0 else -1.0
        recede = np.clip(-sign * across, 0.0, 1.0)
        squeeze = 0.12 * min(1.0, abs(turn) / max(1.0, SLIDE_OF_FACE * (hx1 - hx0)))
        pull = squeeze * recede[None, :] * (xs - mid)[None, :] * face
        grid_x = xs[None, :] - shift + pull
        grid_y = np.broadcast_to(ys[:, None], shift.shape).astype(np.float32)
        if tilt:
            # A few degrees of head turn, kept on the face so the outline walk stays inside the silhouette gate.
            px = view.pivot[0] * fit[0] + fit[1]
            py = view.pivot[1] * fit[0] + fit[2]
            ang = np.deg2rad(-tilt)
            cos_a, sin_a = float(np.cos(ang)), float(np.sin(ang))
            dx = grid_x - px
            dy = grid_y - py
            turned_x = px + dx * cos_a - dy * sin_a
            turned_y = py + dx * sin_a + dy * cos_a
            grid_x = grid_x + face * (turned_x - grid_x)
            grid_y = grid_y + face * (turned_y - grid_y)
        return grid_x.astype(np.float32), grid_y.astype(np.float32)

    def _outline_hold(self, view: ActorView, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """1 inside the face, 0 on the hair and jaw outline, so a slide cannot move the silhouette."""
        head, (hx, hy) = view.parts["head"]
        alpha = np.asarray(head.getchannel("A"))
        scale, ox, oy = view.fit
        rows = np.clip(np.rint((ys - oy) / max(scale, 1e-3) - hy).astype(int), 0, alpha.shape[0] - 1)
        ink = alpha[rows] > 128
        left = np.argmax(ink, axis=1).astype(np.float32)
        right = (alpha.shape[1] - 1 - np.argmax(ink[:, ::-1], axis=1)).astype(np.float32)
        present = ink.any(axis=1)
        left_x = (left + hx) * scale + ox
        right_x = (right + hx) * scale + ox
        # Grid x is actor canvas. Distance to the nearer outline, in those pixels.
        dist = np.minimum(xs[None, :] - left_x[:, None], right_x[:, None] - xs[None, :])
        weight = np.clip(dist / 40.0, 0.0, 1.0)
        weight = weight * weight * (3.0 - 2.0 * weight)
        weight[~present] = 0.0
        return weight.astype(np.float32)


def _edges(alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Left and right silhouette edge of each row. A row with no ink is NaN."""
    ink = alpha > _ALPHA
    present = ink.any(axis=1)
    left = np.argmax(ink, axis=1).astype(np.float32)
    right = (ink.shape[1] - 1 - np.argmax(ink[:, ::-1], axis=1)).astype(np.float32)
    left[~present] = np.nan
    right[~present] = np.nan
    return left, right


def _filled(edge: np.ndarray) -> np.ndarray:
    """Carry the nearest inked edge across empty rows. The inked rows stay where they were drawn."""
    good = np.flatnonzero(~np.isnan(edge))
    out = edge.copy()
    if good.size == 0:
        return np.zeros_like(edge)
    out[: good[0]] = edge[good[0]]
    out[good[-1] + 1 :] = edge[good[-1]]
    missing = np.isnan(out)
    if missing.any():
        index = np.arange(len(out))
        out[missing] = np.interp(index[missing], index[~missing], out[~missing])
    return out.astype(np.float32)


def _smooth_edge(edge: np.ndarray, sigma: float) -> np.ndarray:
    """Vertical blur of one silhouette edge. A single row cannot jump on its own."""
    column = np.asarray(edge, np.float32).reshape(-1, 1)
    return cv2.GaussianBlur(column, (0, 0), sigmaX=0, sigmaY=sigma).ravel()


def _warp_outline(
    image: np.ndarray, src_l: np.ndarray, src_r: np.ndarray, dst_l: np.ndarray, dst_r: np.ndarray,
    chin: int | None = None,
) -> np.ndarray:
    """Move the contour on a coarse mesh. Displacement is bilinear and smoothed on both axes.

    Hair rows share one displacement field, so a strand cannot shear into a one-row slice.
    Below the chin the raw outline stays, so the shoulder edge still tracks the previous frame.
    """
    height, width = image.shape[:2]
    if chin is None or chin >= height:
        chin = height
    sigma, band, mesh = 3.5, 64.0, 8
    # Walk the collar with the head. A raw shoulder jump on the swap frame is what the edge gate measures.
    fade = np.clip((chin + 36 - np.arange(height, dtype=np.float32)) / 48.0, 0.0, 1.0)
    src_l = src_l * (1.0 - fade) + _smooth_edge(src_l, sigma) * fade
    src_r = src_r * (1.0 - fade) + _smooth_edge(src_r, sigma) * fade
    dst_l = dst_l * (1.0 - fade) + _smooth_edge(dst_l, sigma) * fade
    dst_r = dst_r * (1.0 - fade) + _smooth_edge(dst_r, sigma) * fade
    grid_h = (height + mesh - 1) // mesh + 1
    grid_w = (width + mesh - 1) // mesh + 1
    grid = np.empty((grid_h, grid_w), np.float32)
    sample_x = np.minimum(width - 1, np.arange(grid_w, dtype=np.float32) * mesh)
    for iy in range(grid_h):
        y = min(height - 1, iy * mesh)
        src_left, src_right = float(src_l[y]), float(src_r[y])
        dst_left, dst_right = float(dst_l[y]), float(dst_r[y])
        left_w = np.clip((dst_left + band - sample_x) / band, 0.0, 1.0)
        left_w = left_w * left_w * (3.0 - 2.0 * left_w)
        right_w = np.clip((sample_x - (dst_right - band)) / band, 0.0, 1.0)
        right_w = right_w * right_w * (3.0 - 2.0 * right_w)
        from_left = src_left + (sample_x - dst_left)
        from_right = src_right + (sample_x - dst_right)
        interior = np.clip(sample_x, src_left, src_right)
        mapped = interior * (1.0 - left_w) * (1.0 - right_w) + from_left * left_w + from_right * right_w
        both = (left_w > 0) & (right_w > 0)
        mapped[both] = 0.5 * (from_left[both] + from_right[both])
        grid[iy] = mapped
    map_x = cv2.resize(grid, (width, height), interpolation=cv2.INTER_LINEAR)
    disp = map_x - np.arange(width, dtype=np.float32)[None, :]
    hair = cv2.GaussianBlur(disp, (0, 0), sigmaX=0.8, sigmaY=2.2)
    disp = hair * fade[:, None] + disp * (1.0 - fade[:, None])
    map_x = (disp + np.arange(width, dtype=np.float32)[None, :]).astype(np.float32)
    map_y = np.repeat(np.arange(height, dtype=np.float32)[:, None], width, axis=1)
    return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def _outline_blend(blend: float) -> float:
    """Hold the midpoint outline across the painting change, then ease the rest of the walk.

    Leaving the hold in one step moved a shoulder edge by 9 px. The remaining travel
    is spread over the rest of the morph so no frame jumps the silhouette gate.
    """
    delta = blend - 0.5
    hold = 0.10
    if abs(delta) <= hold:
        return 0.5
    span = 0.5 - hold
    u = min(1.0, (abs(delta) - hold) / span)
    return 0.5 + math.copysign(0.5 * u, delta)


def _warp_to_blend(
    painted: np.ndarray, start: np.ndarray, end: np.ndarray, blend: float, chin: int | None = None,
) -> np.ndarray:
    """Warp one painting onto the outline between ``start`` and ``end``. No second painting is mixed in."""
    start_l, start_r = _filled(_edges(start[..., 3])[0]), _filled(_edges(start[..., 3])[1])
    end_l, end_r = _filled(_edges(end[..., 3])[0]), _filled(_edges(end[..., 3])[1])
    src_l, src_r = _filled(_edges(painted[..., 3])[0]), _filled(_edges(painted[..., 3])[1])
    left = start_l * (1.0 - blend) + end_l * blend
    right = start_r * (1.0 - blend) + end_r * blend
    return _warp_outline(painted, src_l, src_r, left, right, chin)


def _remap(image: np.ndarray, matrix: np.ndarray, grid: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    inverse = np.linalg.inv(matrix)
    gx, gy = grid
    map_x = (inverse[0, 0] * gx + inverse[0, 1] * gy + inverse[0, 2]).astype(np.float32)
    map_y = (inverse[1, 0] * gx + inverse[1, 1] * gy + inverse[1, 2]).astype(np.float32)
    return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def _box(matrix: np.ndarray, box: tuple[float, float, float, float]) -> list[float]:
    points = [matrix @ np.array([x, y, 1.0]) for x in (box[0], box[2]) for y in (box[1], box[3])]
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return [round(float(v), 2) for v in (min(xs), min(ys), max(xs), max(ys))]


def load(skin: Path) -> Actor | None:
    """The actor for a finished pack, or None for any other rig."""
    folders = view_folders(Path(skin))
    if not folders:
        return None
    return Actor({view: ActorView(view, folder, doc) for view, (folder, doc) in folders.items()})


# ------------------------------------------------------------------ acting


def available_view(wanted: str, available: Any) -> str:
    present = [view for view in VIEWS if view in available]
    return wanted if wanted in present else present[0]


def view_plan(
    script: list[dict[str, Any]], idx: int, available: Any, rest: Callable[[dict[str, Any]], str],
) -> list[tuple[float, str]]:
    """``[(second, view)]``. A turn is made once, in the pause before the line that asks for it.

    Between lines the puppet stays as it was. ``rest`` is the view of a listener.
    """
    plan: list[tuple[float, str]] = []
    for i, line in enumerate(script):
        own = line.get("speaker") == idx
        wanted = available_view(str((line.get("view") if own else None) or rest(line)), available)
        if not plan:
            plan.append((0.0, wanted))
        elif wanted != plan[-1][1]:
            start = line["startMs"] / 1000
            gap = max(0.0, start - script[i - 1]["endMs"] / 1000)
            plan.append((max(start - min(gap / 2, MORPH_S / 2), plan[-1][0] + 2 * MORPH_S), wanted))
    return plan or [(0.0, available_view("front", available))]


def _swap_time(at: float) -> float:
    """First 24 fps frame whose morph has reached the painting change."""
    start = int(math.floor((at - 0.08) * 24.0))
    for index in range(start, start + 10):
        sample = index / 24.0
        blend = look.ease((sample - (at - MORPH_S)) / (2.0 * MORPH_S))
        if blend >= 0.5:
            return sample
    return at


def _swell(t: float, start: float, length: float) -> float:
    """0 -> 1 -> 0 with no corner at either end."""
    u = (t - start) / length
    return math.sin(math.pi * u) ** 2 if 0.0 < u < 1.0 else 0.0


class Performance:
    """What one character does over a script. Deterministic, and deaf: no audio reaches it."""

    def __init__(
        self, actor: Actor, script: list[dict[str, Any]], idx: int = 0, *, toward: int = 0,
        rest: Callable[[dict[str, Any]], str] = lambda _line: "front",
    ) -> None:
        self.actor, self.script, self.idx, self.toward = actor, script, idx, toward
        self.lines = [line for line in script if line.get("speaker") == idx]
        self.plan = view_plan(script, idx, actor.views, rest)
        self.turns = [
            (at, self.plan[i][1], view) for i, (at, view) in enumerate(self.plan[1:])
        ]
        self.moves = self._moves()

    def _near_turn(self, start: float, end: float) -> bool:
        return any(start < at + MORPH_S and end > at - MORPH_S for at, _a, _b in self.turns)

    def _moves(self) -> list[tuple[float, float, float, float, float]]:
        """(start, length, degrees, nod px, brow raise): one lean per line and a nod where it lands."""
        moves = []
        for n, line in enumerate(self.lines):
            a, b = line["startMs"] / 1000, line["endMs"] / 1000
            seed = 1009 * (self.idx + 1)
            side = 1 if eyes.rand(seed, n) < 0.5 else -1
            wanted = [(a + 0.30, 1.5, side * (0.7 + 0.4 * eyes.rand(seed + 1, n)), 0.8, 0.12), (b - 0.62, 0.6, -0.2 * side, 3.0, 0.08)]
            if b - a > 2.8:
                wanted.append((a + 0.56 * (b - a), 0.6, 0.25 * side, 2.6, 0.10))
            moves += [m for m in wanted if m[0] > a and m[0] + m[1] < b + 0.15 and not self._near_turn(m[0], m[0] + m[1])]
        return moves

    def view_at(self, t: float) -> str:
        return next(view for at, view in reversed(self.plan) if at <= max(t, 0.0))

    def _turning(self, t: float) -> tuple[float, str, str] | None:
        return next(((at, a, b) for at, a, b in self.turns if abs(t - at) < MORPH_S), None)

    def _lids(self, t: float) -> str:
        turn = self._turning(t)
        if turn is not None:
            # A normal blink around the one frame that changes the painting.
            off = abs(t - turn[0])
            if off <= 1.5 / 24:
                return "closed"
            if off <= 2.5 / 24:
                return "half"
        return eyes.blink(t, 7 + self.idx * 13)

    def _gaze(self, t: float, view: str) -> tuple[float, float]:
        facing = {"left": -1, "right": 1}.get(view, 0)
        # Alone, a side view talks to someone standing where the head points.
        toward = self.toward if view == "front" else facing
        look_at = eyes.gaze(t, 101 + self.idx * 57, toward=toward, view=view, facing=facing,
                            camera_bias=0.35 if self.toward == 0 and view == "front" else 0.12)
        turn = self._turning(t)
        if turn is None or t >= turn[0]:
            return look_at
        ahead = 1 if self.actor.look_x(turn[2]) > self.actor.look_x(turn[1]) else -1
        k = look.ease((t - (turn[0] - LEAD_S)) / 0.12)
        return (look_at[0] + (0.95 * ahead - look_at[0]) * k, look_at[1] * (1 - k))

    def mood(self, t: float) -> tuple[str, str, float]:
        """(mood before, mood now, weight of now)."""
        before, now, since = "neutral", "neutral", 1e9
        for line in self.lines:
            start = line["startMs"] / 1000 - 0.15
            if start > t:
                break
            before, now, since = now, brow_draw.resolve(str(line.get("emotion") or "")), t - start
        if self.lines and t > (end := self.lines[-1]["endMs"] / 1000 + 1.2):
            before, now, since = now, "neutral", t - end
        return before, now, look.ease(since / EASE_S)

    def _brows(self, t: float) -> tuple[tuple[float, float], tuple[float, float]]:
        before, now, k = self.mood(t)
        extra = sum(m[4] * _swell(t, m[0], m[1]) for m in self.moves)
        out = []
        for side in (0, 1):
            (r0, a0), (r1, a1) = BROWS[before][side], BROWS[now][side]
            out.append((min(MAX_RAISE, r0 + (r1 - r0) * k + extra), a0 + (a1 - a0) * k))
        return out[0], out[1]

    def _expression(self, t: float, view: str) -> str | None:
        """The mood's own mouth, only in a long silence. Speech always keeps the viseme."""
        ms = t * 1000
        if any(line["startMs"] <= ms <= line["endMs"] for line in self.lines):
            return None
        before = max((line["endMs"] for line in self.lines if line["endMs"] < ms), default=None)
        after = min((line["startMs"] for line in self.lines if line["startMs"] > ms), default=float("inf"))
        if before is None or after - before < SILENT_S * 1000 or not before + 80 <= ms <= after - 80:
            return None
        _was, now, k = self.mood(t)
        name = _EXPRESSION.get(now, now)
        return name if k >= 0.5 and now != "neutral" and name in self.actor.views[view].expressions else None

    def pose(self, t: float, viseme: str = "X") -> Pose:
        view = self.view_at(t)
        turn = self._turning(t)
        blend_from, blend_to, blend = "", "", 0.0
        if turn is not None:
            at, old, new = turn
            blend = look.ease((t - (at - MORPH_S)) / (2 * MORPH_S))
            if 0.0 < blend < 1.0:
                blend_from, blend_to = old, new
                view = new if blend >= 0.5 else old
            else:
                blend = 0.0
        rot = 0.10 * math.sin(0.7 * t + self.idx)
        dy = 0.0
        for start, length, degrees, nod, _raise in self.moves:
            k = _swell(t, start, length)
            rot, dy = rot + degrees * k, dy + nod * k
        slide, tilt = self._slide(t, view)
        return Pose(
            view=view, lids=self._lids(t), gaze=self._gaze(t, view), viseme=viseme,
            expression=self._expression(t, view), brows=self._brows(t), rot=rot, dy=dy,
            breath=0.0011 * math.sin(1.5 * t + 1.3 * self.idx), turn=slide, follow=self._follow(t, view),
            tilt=tilt, blend_from=blend_from, blend_to=blend_to, blend=blend,
        )

    def _slide(self, t: float, view: str) -> tuple[float, float]:
        """Feature shift in actor px, and a small head tilt, around the painting change."""
        turn = self._turning(t)
        if turn is None:
            return 0.0, 0.0
        at, old, new = turn
        ahead = 1.0 if self.actor.look_x(new) > self.actor.look_x(old) else -1.0
        widths = []
        for name in (old, new, view):
            hx0, _y0, hx1, _y1 = self.actor.head_box(name)
            widths.append(hx1 - hx0)
        peak = SLIDE_OF_FACE * max(1.0, max(widths))
        lead = SLIDE_FRAMES / 24.0
        settle = SETTLE_FRAMES / 24.0
        swap_t = _swap_time(at)
        dt = t - swap_t
        hold = 1.0 / 24.0  # the painting changes on this frame
        if -lead <= dt < hold:
            k = 1.0 if dt >= 0.0 else look.ease((dt + lead) / lead)
            return ahead * peak * k, ahead * TILT_DEG * k
        if hold <= dt <= settle + hold:
            u = (dt - hold) / settle
            # Swap sits on the peak. Then the face overshoots and settles.
            if u < 0.4:
                k = 1.0 - 1.40 * (u / 0.4)
            else:
                k = -0.40 * (1.0 - (u - 0.4) / 0.6)
            return ahead * peak * k, ahead * TILT_DEG * k
        return 0.0, 0.0

    def _follow(self, t: float, view: str) -> float:
        """Collar shift that rises and falls through the turn, without a jump at the swap."""
        turn = self._turning(t)
        if turn is None:
            return 0.0
        at, old, new = turn
        ahead = 1.0 if self.actor.look_x(new) > self.actor.look_x(old) else -1.0
        widths = []
        for name in (old, new, view):
            hx0, _y0, hx1, _y1 = self.actor.head_box(name)
            widths.append(hx1 - hx0)
        peak = 0.0081 * max(1.0, max(widths))
        lead = SLIDE_FRAMES / 24.0
        settle = SETTLE_FRAMES / 24.0
        swap_t = _swap_time(at)
        dt = t - swap_t
        hold = 1.0 / 24.0
        if dt < -lead or dt > settle + hold:
            return 0.0
        if dt < hold:
            k = 1.0 if dt >= 0.0 else look.ease((dt + lead) / lead)
        else:
            k = 1.0 - look.ease((dt - hold) / settle)
        return ahead * peak * k
