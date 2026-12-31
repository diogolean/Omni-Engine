"""Convert one Aiwake puppet folder into an ``animind.matrix.v1`` CORE pack.

The conversion copies existing art. It does not call an image model. A brow
with no PNG is drawn from ``facial_rig`` and the ``puppet.json`` ink when the
rig gives a width and a shape.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

from PIL import Image

from products.animind_core.matrix import contract
from shared.paths import assets_root

from . import mapping
from .brows import procedural_brow
from .catalog import puppet as catalog_puppet

STAGE = (1080, 1920)
CHARACTER_ID = re.compile(r"^[a-z0-9_]+$")


def puppets_root(source: Path | None = None) -> Path:
    if source is not None:
        return Path(source)
    env = (os.environ.get("AIWAKE_PUPPETS_DIR") or "").strip()
    if env:
        return Path(env)
    return assets_root() / "puppets"


def import_puppet(
    aiwake_id: str,
    *,
    source: Path | None = None,
    dest: Path | None = None,
) -> Path:
    """Write a CORE pack for ``aiwake_id`` and return the destination folder."""
    root = puppets_root(source)
    _require_id(aiwake_id, "aiwake_id")
    nested = _asset(root, aiwake_id)
    folder = nested if nested is not None and nested.is_dir() else root.resolve()
    manifest_path = _contained(folder, folder / "puppet.json")
    manifest = _json(manifest_path) if manifest_path is not None and manifest_path.is_file() else {}
    if not manifest:
        raise FileNotFoundError(f"{folder}: puppet.json is missing")
    character = str(manifest.get("character_id") or aiwake_id)
    _require_id(character, "character_id")
    out = Path(dest) if dest is not None else Path(os.environ.get("ANIMIND_IMPORT_DIR") or "/tmp/animind-import") / character
    _prepare_dest(out, folder)
    out.mkdir(parents=True, exist_ok=True)
    try:
        missing: dict[str, list[str]] = {"profile": ["view"]}
        views_written: list[str] = []
        if isinstance(manifest.get("views"), dict) and any(key in mapping.VIEW_MAP for key in manifest["views"]):
            for theirs, spec in manifest["views"].items():
                name = mapping.VIEW_MAP.get(str(theirs))
                if name is None or not isinstance(spec, dict):
                    continue
                gone = _write_view_authored(folder, manifest, spec, str(theirs), name, out / "views" / name)
                missing[name] = gone
                views_written.append(name)
        else:
            name = mapping.FLAT_FACING.get(str(manifest.get("facing") or (manifest.get("calibration") or {}).get("facing") or ""), "front")
            gone = _write_flat(folder, manifest, name, out / "views" / name)
            missing[name] = gone
            views_written.append(name)
        for name in contract.REQUIRED_VIEWS:
            if name not in views_written:
                missing.setdefault(name, ["view"])
        record = catalog_puppet(character) or {}
        character_doc = {
            "id": character,
            "name": str(manifest.get("name") or record.get("name") or character),
            "schema": contract.SCHEMA,
            "eyesTrack": False,
            "source": "aiwake",
            "aiwakeId": character,
            "mouthProfile": mapping.ROBOT_PROFILE,
            "profileOptional": True,
            "views": views_written,
            "missing": missing,
        }
        aliases = _pack_aliases(out, views_written)
        _write_json(out / "character.json", character_doc)
        from .robot import score as score_robot

        score_robot(out)
        # Written last, and replaced in one step, so a failed import leaves no import.json.
        _write_json(out / "import.json", {
            "id": character, "missing": missing, "views": views_written, "aliases": aliases,
            "mouthProfile": mapping.ROBOT_PROFILE,
        })
    except Exception:
        if out.exists() and not out.is_symlink():
            _clear(out)
        raise
    return out


def _write_view_authored(
    folder: Path,
    manifest: dict[str, Any],
    spec: dict[str, Any],
    theirs: str,
    name: str,
    out: Path,
) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    gone: list[str] = []
    head = _open(_asset(folder, spec.get("head")), folder)
    body = _open(_asset(folder, spec.get("body")), folder)
    if head is None:
        return ["head", "view"]
    hx, hy = _xy(spec.get("head_xy"))
    bx, by = _xy(spec.get("body_xy"))
    shift_x = max(0, -hx, -bx)
    shift_y = max(0, -hy, -by)
    hx, hy, bx, by = hx + shift_x, hy + shift_y, bx + shift_x, by + shift_y
    canvas = _canvas(manifest, head, (hx, hy), body, (bx, by))
    layers: list[dict[str, Any]] = []
    if body is not None:
        layers.append(_save_layer(out, "torso", body, bx, by, 0))
    else:
        gone.append("torso")
    layers.append(_save_layer(out, "head", head, hx, hy, 2))
    rig = spec.get("facial_rig") if isinstance(spec.get("facial_rig"), dict) else {}
    lids = rig.get("eyes_lids") if isinstance(rig.get("eyes_lids"), dict) else {}
    for ours, keys in mapping.LID_FILES.items():
        path = _first_file(folder, _lid_candidates(folder, spec, lids, keys))
        image = _open(path, folder) if path else None
        if image is None:
            gone.append(ours)
            continue
        layers.append(_save_layer(out, ours, image, hx, hy, 5 if ours == "eyes_half" else 6))
    brows = rig.get("eyebrows") if isinstance(rig.get("eyebrows"), dict) else {}
    for side, ours in (("left", "brow_left"), ("right", "brow_right")):
        path = _first_file(folder, [folder / "eyebrows" / name for name in mapping.BROW_FILES[ours]])
        image = _open(path, folder) if path else None
        node = brows.get(side) if isinstance(brows.get(side), dict) else None
        if image is None:
            image = procedural_brow(node, brows, manifest, side)
        if image is None:
            gone.append(ours)
            continue
        placed, x, y = _seat_brow(image, node, spec.get(f"eyebrow_{side}"), hx, hy)
        layers.append(_save_layer(out, ours, placed, x, y, 8))
    mouth_dir = _mouth_dir(folder, spec, theirs)
    mouth_node = rig.get("mouth") if isinstance(rig.get("mouth"), dict) else {}
    visemes = _seat_mouths(out, "mouths", mapping.VISEME_FILES, mouth_dir, mouth_node, spec, hx, hy, gone, prefix="mouth_")
    expressions = _seat_expressions(out, mouth_dir, mouth_node, spec, hx, hy, gone)
    aliases = _alias_expressions(out, expressions, visemes, gone)
    irises = _irises(lids, spec, hx, hy)
    mouth_at = _mouth_anchor(mouth_node, spec, hx, hy)
    _write_view_json(out, canvas, layers, visemes, expressions, irises, mouth_at, aliases)
    return gone


def _write_flat(folder: Path, manifest: dict[str, Any], name: str, out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    gone: list[str] = []
    files = manifest.get("layers") if isinstance(manifest.get("layers"), dict) else {}
    size = manifest.get("canvas_size") or STAGE
    canvas = (int(size[0]), int(size[1]))
    layers: list[dict[str, Any]] = []
    body = _open(_asset(folder, files.get("body") or "body.png"), folder)
    head = _open(_asset(folder, files.get("head") or "head.png"), folder)
    if head is None:
        return ["head", "view"]
    if body is not None:
        layers.append(_save_trimmed(out, "torso", body, 0))
    else:
        gone.append("torso")
    layers.append(_save_trimmed(out, "head", head, 2))
    for ours, keys in (("eyes_half", ("eyes_half.png", "eyelid_half.png")), ("eyes_closed", ("eyes_blink.png", "eyelid_blink.png"))):
        path = _first_file(folder, [folder / name for name in keys])
        image = _open(path, folder) if path else None
        if image is None:
            gone.append(ours)
            continue
        layers.append(_save_trimmed(out, ours, image, 5 if ours == "eyes_half" else 6))
    anchors = manifest.get("anchors") if isinstance(manifest.get("anchors"), dict) else {}
    for side, ours in (("left", "brow_left"), ("right", "brow_right")):
        path = _first_file(folder, [folder / "eyebrows" / name for name in mapping.BROW_FILES[ours]])
        image = _open(path, folder) if path else None
        eye = anchors.get(f"{side}_eye")
        if image is None or not eye:
            gone.append(ours)
            continue
        radius = int(anchors.get("eye_radius") or 8)
        x = int(round(float(eye[0]) - image.width / 2))
        y = int(round(float(eye[1]) - 2 * radius - image.height / 2))
        layers.append(_save_layer(out, ours, image, x, y, 8))
    mouth_dir = folder / "mouths"
    visemes: dict[str, Any] = {}
    expressions: dict[str, Any] = {}
    mouth_at = anchors.get("mouth")
    for code, filename in mapping.VISEME_FILES.items():
        path = _mouth_file(folder, files, mouth_dir, filename, f"mouth_{code}")
        image = _open(path, folder) if path else None
        if image is None or not mouth_at:
            gone.append(f"mouth_{code}")
            continue
        visemes[code] = _save_centered(out / "mouths" / f"{code}.png", image, float(mouth_at[0]), float(mouth_at[1]), f"mouths/{code}.png")
    for expression, names in mapping.EXPRESSION_FILES.items():
        path = None
        for filename in names:
            path = _mouth_file(folder, files, mouth_dir, filename, filename[:-4])
            if path:
                break
        image = _open(path, folder) if path else None
        if image is None or not mouth_at:
            gone.append(f"rest_{expression}")
            continue
        expressions[expression] = _save_centered(
            out / "expressions" / f"{expression}.png", image, float(mouth_at[0]), float(mouth_at[1]), f"expressions/{expression}.png",
        )
    aliases = _alias_expressions(out, expressions, visemes, gone)
    irises = []
    if anchors.get("left_eye"):
        irises.append([float(anchors["left_eye"][0]), float(anchors["left_eye"][1])])
    if anchors.get("right_eye"):
        irises.append([float(anchors["right_eye"][0]), float(anchors["right_eye"][1])])
    _write_view_json(out, canvas, layers, visemes, expressions, irises, None if not mouth_at else [float(mouth_at[0]), float(mouth_at[1])], aliases)
    return gone


def _seat_mouths(
    out: Path,
    sub: str,
    files: dict[str, str],
    mouth_dir: Path | None,
    mouth_node: dict[str, Any],
    spec: dict[str, Any],
    hx: int,
    hy: int,
    gone: list[str],
    *,
    prefix: str,
) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for code, filename in files.items():
        path = None if mouth_dir is None else _contained(mouth_dir, mouth_dir / filename)
        image = _open(path, mouth_dir) if path else None
        if image is None:
            gone.append(f"{prefix}{code}")
            continue
        seated, x, y = _seat_mouth(image, mouth_node, spec, hx, hy)
        found[code] = _save_layer_file(out / sub / f"{code}.png", seated, x, y, f"{sub}/{code}.png", f"mouth_{code}")
    return found


def _seat_expressions(
    out: Path,
    mouth_dir: Path | None,
    mouth_node: dict[str, Any],
    spec: dict[str, Any],
    hx: int,
    hy: int,
    gone: list[str],
) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for expression, names in mapping.EXPRESSION_FILES.items():
        path = None
        if mouth_dir is not None:
            for filename in names:
                candidate = _contained(mouth_dir, mouth_dir / filename)
                if candidate is not None and candidate.is_file():
                    path = candidate
                    break
        image = _open(path, mouth_dir) if path else None
        if image is None:
            gone.append(f"rest_{expression}")
            continue
        seated, x, y = _seat_mouth(image, mouth_node, spec, hx, hy)
        found[expression] = _save_layer_file(
            out / "expressions" / f"{expression}.png", seated, x, y, f"expressions/{expression}.png", f"expression_{expression}",
        )
    return found


def _alias_expressions(
    out: Path,
    expressions: dict[str, Any],
    visemes: dict[str, Any],
    gone: list[str],
) -> dict[str, Any]:
    """Point a missing expression at the closest mouth that is already on disk."""
    aliases: dict[str, Any] = {}
    for name, sources in mapping.EXPRESSION_ALIASES.items():
        if name in expressions:
            continue
        chosen = None
        for source in sources:
            if source == "teeth" and "D" in visemes:
                chosen = ("D", visemes["D"])
                break
            if source in expressions:
                chosen = (source, expressions[source])
                break
        if chosen is None:
            continue
        origin, layer = chosen
        src = out / str(layer["url"])
        if not src.is_file():
            continue
        dest = out / "expressions" / f"{name}.png"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        expressions[name] = {
            **layer,
            "name": f"expression_{name}",
            "url": f"expressions/{name}.png",
            "alias": True,
            "aliasOf": origin,
        }
        aliases[name] = {"alias": True, "of": origin, "art": "existing"}
        mark = f"rest_{name}"
        if mark in gone:
            gone.remove(mark)
    return aliases


def _pack_aliases(folder: Path, views: list[str]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for name in views:
        doc = _json(folder / "views" / name / "view.json")
        aliases = doc.get("aliases")
        if isinstance(aliases, dict) and aliases:
            found[name] = aliases
    return found


def _seat_mouth(
    image: Image.Image,
    mouth_node: dict[str, Any],
    spec: dict[str, Any],
    hx: int,
    hy: int,
) -> tuple[Image.Image, int, int]:
    if mouth_node.get("target_width"):
        scale = float(mouth_node["target_width"]) / max(1, image.width)
        rot = float(mouth_node.get("rot_deg") or 0.0)
        center = mouth_node.get("center") or [0, 0]
        ax, ay = hx + float(center[0]), hy + float(center[1])
    else:
        mouth = spec.get("mouth") if isinstance(spec.get("mouth"), dict) else {}
        scale = float(mouth.get("scale") or 1.0)
        rot = float(mouth.get("rot_deg") or 0.0)
        ax = hx + float(mouth.get("x") or 0.0)
        ay = hy + float(mouth.get("y") or 0.0)
    resized = image.resize(
        (max(1, int(round(image.width * scale))), max(1, int(round(image.height * scale)))),
        Image.Resampling.LANCZOS,
    )
    if abs(rot) > 0.05:
        resized = resized.rotate(-rot, resample=Image.Resampling.BICUBIC, expand=True)
    return resized, int(round(ax - resized.width / 2)), int(round(ay - resized.height / 2))


def _seat_brow(
    image: Image.Image,
    node: dict[str, Any] | None,
    spot: Any,
    hx: int,
    hy: int,
) -> tuple[Image.Image, int, int]:
    if node and node.get("center"):
        width = max(8, int(round(float(node.get("width") or image.width) * float(node.get("scale_x") or 1.0) * float(node.get("width_scale") or 1.0) + float(node.get("width_delta") or 0.0))))
        scale = width / max(1, image.width)
        fitted = image.resize((width, max(1, int(round(image.height * scale)))), Image.Resampling.LANCZOS)
        rot = float(node.get("neutral_tilt") or 0.0) + float(node.get("horizon_tilt") or 0.0)
        if abs(rot) > 0.05:
            fitted = fitted.rotate(rot, resample=Image.Resampling.BICUBIC, expand=True)
        ax = hx + float(node["center"][0]) + float(node.get("offset_x") or 0.0)
        ay = hy + float(node["center"][1]) + float(node.get("offset_y") or 0.0)
        return fitted, int(round(ax - fitted.width / 2)), int(round(ay - fitted.height / 2))
    if isinstance(spot, dict) and "x" in spot:
        rot = float(spot.get("rot_deg") or 0.0)
        fitted = image.rotate(-rot, resample=Image.Resampling.BICUBIC, expand=True) if rot else image
        ax, ay = hx + float(spot["x"]), hy + float(spot["y"])
        return fitted, int(round(ax - fitted.width / 2)), int(round(ay - fitted.height / 2))
    return image, hx, hy


def _mouth_dir(folder: Path, spec: dict[str, Any], theirs: str) -> Path | None:
    rig = spec.get("facial_rig") if isinstance(spec.get("facial_rig"), dict) else {}
    mouth = rig.get("mouth") if isinstance(rig.get("mouth"), dict) else {}
    if mouth.get("asset_dir"):
        path = _asset(folder, mouth.get("asset_dir"))
        if path is not None and path.is_dir():
            return path
    native = mapping.MOUTH_VIEW_DIR.get(theirs, theirs)
    for candidate in (
        folder / "mouths" / native,
        folder / "mouths" / "expressions",
        folder / "mouths",
    ):
        safe = _contained(folder, candidate)
        marker = None if safe is None else _contained(folder, safe / "mouth_X.png")
        if safe is not None and safe.is_dir() and marker is not None and marker.is_file():
            return safe
    return None


def _lid_candidates(folder: Path, spec: dict[str, Any], lids: dict[str, Any], keys: tuple[str, ...]) -> list[Path]:
    found: list[Path] = []
    for key in ("half_asset", "full_asset", "asset"):
        value = lids.get(key)
        if not value:
            continue
        path = _asset(folder, value)
        if path is not None and (path.name in keys or any(path.name.endswith(name) for name in keys)):
            found.append(path)
    head = _asset(folder, spec.get("head") or "views")
    view_dir = head.parent if head is not None else None
    if view_dir is not None:
        for name in keys:
            path = _contained(folder, view_dir / name)
            if path is not None:
                found.append(path)
    return found


def _mouth_file(folder: Path, files: dict[str, Any], mouth_dir: Path, filename: str, layer_key: str) -> Path | None:
    listed = files.get(layer_key)
    if listed:
        path = _asset(folder, listed)
        if path is not None and path.is_file():
            return path
    for candidate in (mouth_dir / filename, folder / "mouths" / "expressions" / filename, folder / filename):
        path = _contained(folder, candidate)
        if path is not None and path.is_file():
            return path
    return None


def _irises(lids: dict[str, Any], spec: dict[str, Any], hx: int, hy: int) -> list[list[float]]:
    points: list[list[float]] = []
    for side in ("left", "right"):
        node = lids.get(side) if isinstance(lids.get(side), dict) else None
        if node and node.get("center"):
            points.append([hx + float(node["center"][0]), hy + float(node["center"][1])])
            continue
        spot = spec.get(f"eye_lid_{side}")
        if isinstance(spot, dict) and "x" in spot:
            points.append([hx + float(spot["x"]), hy + float(spot["y"])])
    return points


def _mouth_anchor(mouth_node: dict[str, Any], spec: dict[str, Any], hx: int, hy: int) -> list[float] | None:
    if mouth_node.get("center"):
        return [hx + float(mouth_node["center"][0]), hy + float(mouth_node["center"][1])]
    mouth = spec.get("mouth") if isinstance(spec.get("mouth"), dict) else {}
    if "x" in mouth and "y" in mouth:
        return [hx + float(mouth["x"]), hy + float(mouth["y"])]
    return None


def _canvas(
    manifest: dict[str, Any],
    head: Image.Image,
    head_xy: tuple[int, int],
    body: Image.Image | None,
    body_xy: tuple[int, int],
) -> tuple[int, int]:
    dock = manifest.get("auto_dock") if isinstance(manifest.get("auto_dock"), dict) else {}
    if isinstance(dock.get("canvas"), list) and len(dock["canvas"]) == 2:
        return int(dock["canvas"][0]), int(dock["canvas"][1])
    width = max(STAGE[0], head_xy[0] + head.width, 0 if body is None else body_xy[0] + body.width)
    height = max(STAGE[1], head_xy[1] + head.height, 0 if body is None else body_xy[1] + body.height)
    return width, height


def _write_view_json(
    out: Path,
    canvas: tuple[int, int],
    layers: list[dict[str, Any]],
    visemes: dict[str, Any],
    expressions: dict[str, Any],
    irises: list[list[float]],
    mouth: list[float] | None,
    aliases: dict[str, Any] | None = None,
) -> None:
    doc = {
        "canvas": {"w": canvas[0], "h": canvas[1]},
        "layers": layers,
        "visemes": visemes,
        "expressions": expressions,
        "aliases": aliases or {},
        "mouthQA": {"irises": irises, "mouthless": True, "mouth": mouth},
        "anchors": {
            "left_eye": irises[0] if irises else None,
            "right_eye": irises[1] if len(irises) > 1 else None,
            "mouth": mouth,
        },
    }
    (out / "view.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")


def _save_layer(out: Path, name: str, image: Image.Image, x: int, y: int, z: int) -> dict[str, Any]:
    return _save_layer_file(out / f"{name}.png", image, x, y, f"{name}.png", name, z)


def _save_trimmed(out: Path, name: str, image: Image.Image, z: int) -> dict[str, Any]:
    box = image.getchannel("A").getbbox()
    if box:
        return _save_layer(out, name, image.crop(box), box[0], box[1], z)
    return _save_layer(out, name, image, 0, 0, z)


def _save_centered(path: Path, image: Image.Image, x: float, y: float, url: str) -> dict[str, Any]:
    return _save_layer_file(path, image, int(round(x - image.width / 2)), int(round(y - image.height / 2)), url, path.stem)


def _save_layer_file(path: Path, image: Image.Image, x: int, y: int, url: str, name: str, z: int = 10) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return {"name": name, "url": url, "x": int(x), "y": int(y), "w": image.width, "h": image.height, "z": z}


def _first_file(folder: Path, names: tuple[str, ...] | list[Path]) -> Path | None:
    for name in names:
        path = name if isinstance(name, Path) else folder / str(name)
        safe = _contained(folder, path)
        if safe is not None and safe.is_file():
            return safe
    return None


def _open(path: Path | None, root: Path) -> Image.Image | None:
    safe = _contained(root, path) if path is not None else None
    if safe is None or not safe.is_file():
        return None
    with Image.open(safe) as image:
        return image.convert("RGBA")


def _require_id(value: str, label: str) -> None:
    if not CHARACTER_ID.fullmatch(value):
        raise ValueError(f"{label} must match {CHARACTER_ID.pattern}")


def _asset(root: Path, raw: Any) -> Path | None:
    """Resolve a manifest path that stays inside ``root``. ``..``, absolutes, and escaping symlinks are rejected."""
    text = str(raw or "").strip()
    if not text:
        return None
    relative = Path(text)
    if relative.is_absolute() or ".." in relative.parts:
        return None
    return _contained(root, root / relative)


def _contained(root: Path, path: Path | None) -> Path | None:
    if path is None:
        return None
    try:
        resolved = path.resolve()
        base = root.resolve()
    except OSError:
        return None
    if not resolved.is_relative_to(base):
        return None
    return resolved


def _json(path: Path) -> dict[str, Any]:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _xy(value: Any) -> tuple[int, int]:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return int(value[0]), int(value[1])
    return 0, 0


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    if path.is_symlink():
        raise ValueError(f"refusing to write {path}: destination is a symlink")
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _prepare_dest(out: Path, source: Path) -> None:
    """Replace a previous import. Any other existing destination is left untouched."""
    if out.is_symlink():
        raise ValueError(f"refusing to write {out}: destination is a symlink")
    dest = out.resolve()
    origin = source.resolve()
    if dest == origin or dest.is_relative_to(origin) or origin.is_relative_to(dest):
        raise ValueError(f"refusing to write {out}: destination overlaps the source {source}")
    if not out.exists():
        return
    if not out.is_dir() or not (out / "import.json").is_file() or (out / "import.json").is_symlink():
        raise ValueError(f"refusing to delete {out}: no previous import.json")
    _clear(out)


def _clear(folder: Path) -> None:
    base = folder.resolve()
    for path in sorted(folder.rglob("*"), reverse=True):
        if path.is_symlink() or path.is_file():
            path.unlink()
            continue
        if path.is_dir():
            if not path.resolve().is_relative_to(base):
                raise ValueError(f"refusing to delete {path}: it leaves {folder}")
            path.rmdir()
    if folder.is_dir():
        folder.rmdir()
