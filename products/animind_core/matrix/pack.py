"""Read a puppet folder into matrix views and measure its face.

Layouts read here: the CORE cut (``views/<view>/view.json``), the app puppet
(``puppet.json`` views ``front``, ``three-quarter``, ``three-quarter-right``, ``profile``
with files under ``layers/<view>/``), a flat Aiwake skin (``puppet.json`` with ``layers``)
and a view-authored Aiwake skin (``puppet.json`` with ``facing_*`` views).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from . import contract

INK = 128  # alpha that counts as drawn


@dataclass
class Sprite:
    image: Image.Image
    x: int
    y: int
    _masks: dict[tuple[tuple[int, int], int], np.ndarray] = field(default_factory=dict, repr=False, compare=False)

    @cached_property
    def array(self) -> np.ndarray:
        return np.asarray(self.image)

    @cached_property
    def box(self) -> tuple[int, int, int, int] | None:
        """Canvas box of the drawn pixels, or None for an empty placeholder."""
        found = self.image.getchannel("A").point(lambda a: 255 if a >= INK else 0).getbbox()
        return None if found is None else (self.x + found[0], self.y + found[1], self.x + found[2], self.y + found[3])

    @property
    def drawn(self) -> bool:
        return self.box is not None

    def on(self, size: tuple[int, int]) -> np.ndarray:
        """RGBA array the size of the canvas."""
        canvas = Image.new("RGBA", size, (0, 0, 0, 0))
        canvas.paste(self.image, (self.x, self.y))
        return np.asarray(canvas)

    def mask(self, size: tuple[int, int], alpha: int = INK) -> np.ndarray:
        """Canvas mask of the pixels at or above ``alpha``."""
        found = self._masks.get((size, alpha))
        if found is None:
            found = np.zeros((size[1], size[0]), bool)
            x0, y0 = max(0, self.x), max(0, self.y)
            x1, y1 = min(size[0], self.x + self.image.width), min(size[1], self.y + self.image.height)
            if x1 > x0 and y1 > y0:
                found[y0:y1, x0:x1] = self.array[y0 - self.y:y1 - self.y, x0 - self.x:x1 - self.x, 3] >= alpha
            self._masks[(size, alpha)] = found
        return found


@dataclass
class Face:
    """Measured in canvas pixels. ``eyes`` and ``irises`` run left to right on the screen."""

    eye_line: float
    chin: float
    eyes: list[tuple[int, int, int, int]]
    irises: list[tuple[float, float]]
    mouth: tuple[float, float] | None

    @property
    def height(self) -> float:
        return max(1.0, self.chin - self.eye_line)

    @property
    def eye_mid(self) -> float:
        return sum(x for x, _y in self.irises) / len(self.irises)


@dataclass
class View:
    name: str
    size: tuple[int, int]
    layers: dict[str, Sprite]
    visemes: dict[str, Sprite]
    expressions: dict[str, Sprite]
    source: str
    eyes_track: bool = True
    document: dict[str, Any] = field(default_factory=dict)

    @property
    def look(self) -> int:
        return contract.LOOK[self.name]

    def layer(self, name: str) -> Sprite | None:
        found = self.layers.get(name) or (self.layers.get("body") if name == "torso" else None)
        return found if found is not None and found.drawn else None

    def mouth(self, name: str) -> Sprite | None:
        """A viseme, the smile, or an expression's resting sprite."""
        found = self.visemes.get(name)
        if found is None:
            key = {"smile": "smug_smile"}.get(name, name)
            found = self.expressions.get(key) or self.expressions.get(name)
        return found if found is not None and found.drawn else None

    @cached_property
    def head_canvas(self) -> np.ndarray:
        head = self.layer("head")
        return head.on(self.size) if head else np.zeros((self.size[1], self.size[0], 4), np.uint8)

    @cached_property
    def face(self) -> Face | None:
        return measure(self)


@dataclass
class Pack:
    folder: Path
    name: str
    eyes_track: bool
    views: dict[str, View]
    layout: str
    profile_optional: bool = False


def _json(path: Path) -> dict[str, Any]:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _open(path: Path) -> Image.Image | None:
    if not path.is_file():
        return None
    with Image.open(path) as image:
        return image.convert("RGBA")


def load_view(folder: Path, name: str, *, eyes_track: bool = True) -> View | None:
    """``folder`` is one CORE view directory. Missing files are left out, never invented."""
    doc = _json(folder / "view.json")
    if not doc:
        return None

    def sprite(row: Any) -> Sprite | None:
        if not isinstance(row, dict) or not row.get("url"):
            return None
        relative = str(row["url"]).replace("\\", "/").split("?", 1)[0]
        marker = f"/views/{folder.name}/"
        relative = relative.split(marker, 1)[1] if marker in relative else relative
        if relative.startswith("/") or ".." in relative.split("/"):
            return None
        image = _open(folder / relative)
        return None if image is None else Sprite(image, int(row.get("x", 0)), int(row.get("y", 0)))

    def group(rows: dict[str, Any]) -> dict[str, Sprite]:
        return {key: found for key, row in rows.items() if (found := sprite(row)) is not None}

    canvas = doc.get("canvas") or {}
    layers = group({row.get("name"): row for row in doc.get("layers") or [] if isinstance(row, dict)})
    expressions = _expressions(folder, doc.get("expressions") or {})
    return View(
        name, (int(canvas.get("w", 1080)), int(canvas.get("h", 1920))), layers,
        group(doc.get("visemes") or {}), expressions, str(folder), eyes_track, doc,
    )


def _expressions(folder: Path, rows: Any) -> dict[str, Sprite]:
    """Load expression mouths by the contract name. Folder order is ignored."""
    found: dict[str, Sprite] = {}
    items = rows.items() if isinstance(rows, dict) else (
        (str(row.get("name") or ""), row) for row in rows if isinstance(row, dict)
    )
    for raw, row in items:
        key = str(raw or "").strip().lower()
        canon = key if key in contract.MOUTH_SHAPES else contract.ALIASES.get(key)
        if canon is None or not isinstance(row, dict) or not row.get("url"):
            continue
        relative = str(row["url"]).replace("\\", "/").split("?", 1)[0]
        marker = f"/views/{folder.name}/"
        relative = relative.split(marker, 1)[1] if marker in relative else relative
        if relative.startswith("/") or ".." in relative.split("/"):
            continue
        image = _open(folder / relative)
        if image is not None:
            found[canon] = Sprite(image, int(row.get("x", 0)), int(row.get("y", 0)))
    for name in contract.EXPRESSION_ORDER:
        if name in found:
            continue
        path = folder / contract.expression_file(name)
        image = _open(path)
        if image is not None:
            found[name] = Sprite(image, 0, 0)
    return found


def _trimmed(image: Image.Image, x: int = 0, y: int = 0) -> Sprite:
    box = image.getchannel("A").getbbox()
    return Sprite(image.crop(box), x + box[0], y + box[1]) if box else Sprite(Image.new("RGBA", (2, 2)), 0, 0)


_AIWAKE_LAYERS = {
    "body": "torso", "head": "head", "collar": "neck", "eyes_open": "eyes", "eyes_half": "eyes_half", "eyes_blink": "eyes_closed",
}
_AIWAKE_RESTS = {"mouth_X_neutral": "neutral", "mouth_smug_smile": "smug_smile", "mouth_stressed_grimace": "stressed_grimace", "mouth_shock": "surprised"}


def _aiwake_flat(folder: Path, manifest: dict[str, Any], eyes_track: bool) -> dict[str, View]:
    size = tuple(int(v) for v in manifest.get("canvas_size") or (1080, 1920))
    files = manifest.get("layers") or {}

    def read(key: str) -> Sprite | None:
        image = _open(folder / str(files[key])) if files.get(key) else None
        return None if image is None else _trimmed(image)

    layers = {ours: found for theirs, ours in _AIWAKE_LAYERS.items() if (found := read(theirs)) is not None}
    for side in ("left", "right"):
        image = _open(folder / "eyebrows" / f"eyebrow_{side}.png")
        spot = (manifest.get("anchors") or {}).get(f"{side}_eye")
        if image is not None and spot:
            layers[f"brow_{side}"] = _centred(image, spot[0], spot[1] - 2 * int((manifest["anchors"]).get("eye_radius") or 8))
    visemes = {code: found for code in contract.VISEMES if (found := read(f"mouth_{code}")) is not None}
    rests = {ours: found for theirs, ours in _AIWAKE_RESTS.items() if (found := read(theirs)) is not None}
    anchors = manifest.get("anchors") or {}
    facing = {"left": "left", "right": "right", "front": "front"}.get(str(manifest.get("facing") or ""), "")
    if not facing and anchors.get("mouth") and anchors.get("left_eye") and anchors.get("right_eye"):
        middle = (anchors["left_eye"][0] + anchors["right_eye"][0]) / 2
        head = layers.get("head")
        centre = (head.box[0] + head.box[2]) / 2 if head and head.box else middle
        skew = (middle - centre) / max(1, size[0])
        facing = "front" if abs(skew) < 0.02 else "left" if skew < 0 else "right"
    doc = {"anchors": anchors}
    return {facing or "front": View(facing or "front", size, layers, visemes, rests, str(folder), eyes_track, doc)}


def _centred(image: Image.Image, x: float, y: float, turn: float = 0.0) -> Sprite:
    turned = image.rotate(-turn, Image.Resampling.BICUBIC, expand=True) if turn else image
    return _trimmed(turned, int(round(x - turned.width / 2)), int(round(y - turned.height / 2)))


def _aiwake_views(folder: Path, manifest: dict[str, Any], eyes_track: bool) -> dict[str, View]:
    found: dict[str, View] = {}
    for theirs, name in (("facing_front", "front"), ("facing_left", "left"), ("facing_right", "right")):
        spec = (manifest.get("views") or {}).get(theirs)
        if not isinstance(spec, dict):
            continue
        layers: dict[str, Sprite] = {}
        for key, ours in (("body", "torso"), ("head", "head")):
            image = _open(folder / str(spec.get(key) or ""))
            if image is not None:
                x, y = spec.get(f"{key}_xy") or (0, 0)
                layers[ours] = _trimmed(image, int(x), int(y))
        if "head" not in layers:
            continue
        hx, hy = spec.get("head_xy") or (0, 0)

        def spot(key: str) -> tuple[float, float] | None:
            row = spec.get(key)
            return (hx + float(row["x"]), hy + float(row["y"])) if isinstance(row, dict) and "x" in row else None

        for side in ("left", "right"):
            brow, at = _open(folder / "eyebrows" / f"eyebrow_{side}.png"), spot(f"eyebrow_{side}")
            if brow is not None and at:
                layers[f"brow_{side}"] = _centred(brow, *at, float(spec[f"eyebrow_{side}"].get("rot_deg") or 0))
        visemes, rests = {}, {}
        at = spot("mouth")
        if at:
            scale = float(spec["mouth"].get("scale") or 1.0)

            def seated(path: Path) -> Sprite | None:
                image = _open(path)
                if image is None:
                    return None
                image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
                return _centred(image, *at, float(spec["mouth"].get("rot_deg") or 0))

            for code in contract.VISEMES:
                if (sprite := seated(folder / "mouths" / f"mouth_{code}.png")) is not None:
                    visemes[code] = sprite
            for file, ours in (("smug", "smug_smile"), ("angry", "angry"), ("shock", "surprised"), ("sad", "sad"), ("neutral", "neutral"), ("triumph", "happy")):
                if (sprite := seated(folder / "mouths" / "expressions" / f"mouth_{file}.png")) is not None:
                    rests[ours] = sprite
        eyes = [spot("eye_lid_left"), spot("eye_lid_right")]
        anchors = {"left_eye": eyes[0], "right_eye": eyes[1], "mouth": at} if all(eyes) else {}
        canvas = manifest.get("canvas_size") or (1080, 1920)
        found[name] = View(name, (int(canvas[0]), int(canvas[1])), layers, visemes, rests, str(folder), eyes_track, {"anchors": anchors})
    return found


_APP_VIEWS = {
    "front": "front",
    "three-quarter": "left",
    "three_quarter": "left",
    "three_quarter_left": "left",
    "three-quarter-right": "right",
    "three_quarter_right": "right",
    "profile": "profile",
}


def _app_layout(manifest: dict[str, Any]) -> bool:
    views = manifest.get("views")
    return isinstance(views, dict) and any(key in views for key in _APP_VIEWS)


def _safe_join(root: Path, relative: str) -> Path | None:
    relative = str(relative).replace("\\", "/").split("?", 1)[0]
    if not relative or relative.startswith("/") or ".." in relative.split("/"):
        return None
    return root / relative


def _app_view(folder: Path, name: str, spec: dict[str, Any], eyes_track: bool) -> View | None:
    """One app view. ``url`` is relative to ``base`` (``layers/<view>/``)."""
    base = _safe_join(folder, str(spec.get("base") or f"layers/{name}/"))
    if base is None:
        return None

    def sprite(row: Any) -> Sprite | None:
        if not isinstance(row, dict) or not row.get("url"):
            return None
        path = _safe_join(base, str(row["url"]))
        image = None if path is None else _open(path)
        return None if image is None else Sprite(image, int(row.get("x", 0)), int(row.get("y", 0)))

    def group(rows: Any) -> dict[str, Sprite]:
        if isinstance(rows, dict):
            return {key: found for key, row in rows.items() if (found := sprite(row)) is not None}
        if isinstance(rows, list):
            return {str(row.get("name")): found for row in rows if isinstance(row, dict) and (found := sprite(row)) is not None}
        return {}

    canvas = spec.get("canvas") or {}
    layers = group(spec.get("layers") or [])
    if "head" not in layers:
        return None
    return View(
        name, (int(canvas.get("w", 1080)), int(canvas.get("h", 1920))), layers,
        group(spec.get("visemes") or {}), group(spec.get("expressions") or {}), str(base), eyes_track, spec,
    )


def _app_views(folder: Path, manifest: dict[str, Any], eyes_track: bool) -> dict[str, View]:
    found: dict[str, View] = {}
    for theirs, spec in (manifest.get("views") or {}).items():
        name = _APP_VIEWS.get(str(theirs))
        if name is None or not isinstance(spec, dict):
            continue
        view = _app_view(folder, name, spec, eyes_track)
        if view is not None:
            found[name] = view
    return found


def tracks_eyes(folder: Path, override: bool | None = None) -> bool:
    """False for a robot. An explicit flag wins. ``humanEyes`` on an app view keeps tracking on."""
    if override is not None:
        return override
    for name in ("matrix.json", "character.json", "puppet.json"):
        doc = _json(folder / name)
        for key in ("eyesTrack", "eyes_track"):
            if isinstance(doc.get(key), bool):
                return doc[key]
    puppet = _json(folder / "puppet.json")
    views = puppet.get("views") if isinstance(puppet.get("views"), dict) else {}
    if any(isinstance(view, dict) and view.get("humanEyes") for view in views.values()):
        return True
    aiwake = (folder / "puppet.json").is_file() and not (folder / "rig.json").is_file()
    return not aiwake or (folder / "human_eyes").is_dir()


def load(folder: Path, *, family: bool = True, eyes_track: bool | None = None) -> Pack:
    """The pack in ``folder``.

    The approved packs keep the real front and the profile in ``<id>_front`` and ``<id>_profile``;
    ``<id>/views/front`` there is a copy of the three-quarter. ``family`` reads those siblings.
    """
    folder = Path(folder)
    track = tracks_eyes(folder, eyes_track)
    optional_profile = bool(_json(folder / "character.json").get("profileOptional"))
    if (folder / "views").is_dir() and any((folder / "views" / name / "view.json").is_file() for name in contract.VIEWS):
        views = {
            name: view for name in contract.VIEWS
            if (view := load_view(folder / "views" / name, name, eyes_track=track)) is not None
        }
        if family:
            for suffix, own, name in (("front", "front", "front"), ("profile", "left", "profile")):
                sibling = folder.parent / f"{folder.name}_{suffix}" / "views" / own
                view = load_view(sibling, name, eyes_track=track)
                if view is not None:
                    views[name] = view
        return Pack(folder, folder.name, track, views, "core", optional_profile)
    manifest = _json(folder / "puppet.json")
    if _app_layout(manifest):
        return Pack(folder, folder.name, track, _app_views(folder, manifest, track), "app", optional_profile)
    if manifest.get("views"):
        return Pack(folder, folder.name, track, _aiwake_views(folder, manifest, track), "aiwake-views", optional_profile)
    if manifest.get("layers"):
        return Pack(folder, folder.name, track, _aiwake_flat(folder, manifest, track), "aiwake-flat", optional_profile)
    raise FileNotFoundError(f"{folder}: no views/<view>/view.json and no Aiwake puppet.json")


def _blobs(mask: np.ndarray, count: int) -> list[tuple[int, int, int, int, float, float]]:
    """The ``count`` largest blobs as (x0, y0, x1, y1, cx, cy), left to right."""
    total, _labels, stats, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    order = sorted(range(1, total), key=lambda i: -stats[i][4])[:count]
    rows = [(*(int(v) for v in (s[0], s[1], s[0] + s[2], s[1] + s[3])), float(c[0]), float(c[1]))
            for i in order for s, c in ((stats[i], centres[i]),)]
    return sorted(rows)


def _eye_pairs(view: View) -> tuple[list[tuple[int, int, int, int]], list[tuple[float, float]]]:
    wanted = 1 if view.name == "profile" else 2
    boxes: list[tuple[int, int, int, int]] = []
    irises: list[tuple[float, float]] = []
    socket = view.layer("eye_socket") or view.layer("eye_white")
    if socket:
        found = _blobs(socket.array[..., 3] >= INK, wanted)
        boxes = [(socket.x + b[0], socket.y + b[1], socket.x + b[2], socket.y + b[3]) for b in found]
    iris = view.layer("iris")
    if iris:
        found = _blobs(iris.array[..., 3] >= INK, wanted)
        irises = [(iris.x + b[4], iris.y + b[5]) for b in found]
    anchors = view.document.get("anchors") or {}
    if len(irises) < wanted:
        points = (view.document.get("mouthQA") or {}).get("irises") or (view.document.get("eyeRig") or {}).get("irises") or []
        if not points and anchors.get("left_eye") and anchors.get("right_eye"):
            points = [anchors["left_eye"], anchors["right_eye"]]
        irises = sorted((float(p[0]), float(p[1])) for p in points) or irises
    if not irises:
        irises = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
    if not boxes and irises:
        lids = view.layer("eyes") or view.layer("eyes_closed")
        found = _blobs(lids.array[..., 3] >= INK, wanted) if lids else []
        boxes = [(lids.x + b[0], lids.y + b[1], lids.x + b[2], lids.y + b[3]) for b in found] if lids else []
    if not boxes and len(irises) > 1:
        half = max(4, int(0.18 * (irises[-1][0] - irises[0][0])))
        boxes = [(int(x) - half, int(y) - half, int(x) + half, int(y) + half) for x, y in irises]
    return boxes, irises


def measure(view: View) -> Face | None:
    head = view.layer("head")
    boxes, irises = _eye_pairs(view)
    if head is None or not irises:
        return None
    eye_line = sum(y for _x, y in irises) / len(irises)
    rest = view.mouth("X")
    mouth = ((rest.box[0] + rest.box[2]) / 2, (rest.box[1] + rest.box[3]) / 2) if rest and rest.box else None
    solid = view.head_canvas[..., 3] >= INK
    left, _top, right, bottom = head.box
    middle = sum(x for x, _y in irises) / len(irises)
    # The jaw under the mouth. Hair beside the face can hang lower than the chin.
    start = mouth[0] if mouth else middle
    centre = (left + right) / 2
    reach = 0.12 * (right - left)
    columns = np.linspace(start - reach, start + reach, 9) if view.name != "profile" else np.linspace(start, start + (centre - start) * 0.5, 9)
    floor = mouth[1] if mouth else eye_line
    lows = []
    for column in columns.astype(int):
        if 0 <= column < solid.shape[1]:
            rows = np.nonzero(solid[:, column])[0]
            if rows.size and rows[-1] > floor:
                lows.append(int(rows[-1]) + 1)
    chin = float(np.median(lows)) if lows else float(bottom)
    return Face(eye_line, chin, boxes, irises, mouth)
