"""Convert one Aiwake puppet folder into an ``animind.matrix.v1`` CORE pack.

The conversion copies existing art. It does not call an image model and it does
not invent a part the source folder does not contain.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from PIL import Image

from products.animind_core.matrix import contract
from shared.paths import assets_root

from . import mapping
from .catalog import puppet as catalog_puppet

STAGE = (1080, 1920)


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
    folder = root / aiwake_id if (root / aiwake_id).is_dir() else root
    manifest = _json(folder / "puppet.json")
    if not manifest:
        raise FileNotFoundError(f"{folder}: puppet.json is missing")
    character = str(manifest.get("character_id") or aiwake_id)
    out = Path(dest) if dest is not None else Path(os.environ.get("ANIMIND_IMPORT_DIR") or "/tmp/animind-import") / character
    if out.exists():
        _clear(out)
    out.mkdir(parents=True, exist_ok=True)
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
    (out / "character.json").write_text(json.dumps(character_doc, indent=2), encoding="utf-8")
    (out / "import.json").write_text(json.dumps({
        "id": character, "missing": missing, "views": views_written, "aliases": aliases,
        "mouthProfile": mapping.ROBOT_PROFILE,
    }, indent=2), encoding="utf-8")
    from .robot import score as score_robot

    score_robot(out)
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
    head = _open(folder / str(spec.get("head") or ""))
    body = _open(folder / str(spec.get("body") or ""))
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
        image = _open(path) if path else None
        if image is None:
            gone.append(ours)
            continue
        layers.append(_save_layer(out, ours, image, hx, hy, 5 if ours == "eyes_half" else 6))
    brows = rig.get("eyebrows") if isinstance(rig.get("eyebrows"), dict) else {}
    for side, ours in (("left", "brow_left"), ("right", "brow_right")):
        path = _first_file(folder / "eyebrows", mapping.BROW_FILES[ours])
        image = _open(path) if path else None
        if image is None:
            gone.append(ours)
            continue
        placed, x, y = _seat_brow(image, brows.get(side) if isinstance(brows.get(side), dict) else None, spec.get(f"eyebrow_{side}"), hx, hy)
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
    body = _open(folder / str(files.get("body") or "body.png"))
    head = _open(folder / str(files.get("head") or "head.png"))
    if head is None:
        return ["head", "view"]
    if body is not None:
        layers.append(_save_trimmed(out, "torso", body, 0))
    else:
        gone.append("torso")
    layers.append(_save_trimmed(out, "head", head, 2))
    for ours, keys in (("eyes_half", ("eyes_half.png", "eyelid_half.png")), ("eyes_closed", ("eyes_blink.png", "eyelid_blink.png"))):
        path = _first_file(folder, keys)
        image = _open(path) if path else None
        if image is None:
            gone.append(ours)
            continue
        layers.append(_save_trimmed(out, ours, image, 5 if ours == "eyes_half" else 6))
    anchors = manifest.get("anchors") if isinstance(manifest.get("anchors"), dict) else {}
    for side, ours in (("left", "brow_left"), ("right", "brow_right")):
        path = _first_file(folder / "eyebrows", mapping.BROW_FILES[ours])
        image = _open(path) if path else None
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
        image = _open(path) if path else None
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
        image = _open(path) if path else None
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
        path = None if mouth_dir is None else mouth_dir / filename
        image = _open(path) if path and path.is_file() else None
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
                candidate = mouth_dir / filename
                if candidate.is_file():
                    path = candidate
                    break
        image = _open(path) if path else None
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
        path = folder / str(mouth["asset_dir"])
        if path.is_dir():
            return path
    native = mapping.MOUTH_VIEW_DIR.get(theirs, theirs)
    for candidate in (
        folder / "mouths" / native,
        folder / "mouths" / "expressions",
        folder / "mouths",
    ):
        if candidate.is_dir() and (candidate / "mouth_X.png").is_file():
            return candidate
    return None


def _lid_candidates(folder: Path, spec: dict[str, Any], lids: dict[str, Any], keys: tuple[str, ...]) -> list[Path]:
    found: list[Path] = []
    for key in ("half_asset", "full_asset", "asset"):
        value = lids.get(key)
        if not value:
            continue
        path = folder / str(value)
        if path.name in keys or any(path.name.endswith(name) for name in keys):
            found.append(path)
    view_dir = folder / Path(str(spec.get("head") or "views")).parent
    for name in keys:
        found.append(view_dir / name)
    return found


def _mouth_file(folder: Path, files: dict[str, Any], mouth_dir: Path, filename: str, layer_key: str) -> Path | None:
    listed = files.get(layer_key)
    if listed:
        path = folder / str(listed)
        if path.is_file():
            return path
    for candidate in (mouth_dir / filename, folder / "mouths" / "expressions" / filename, folder / filename):
        if candidate.is_file():
            return candidate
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
    if names and isinstance(names[0], Path):
        for path in names:  # type: ignore[assignment]
            if path.is_file():
                return path
        return None
    for name in names:
        path = folder / str(name)
        if path.is_file():
            return path
    return None


def _open(path: Path | None) -> Image.Image | None:
    if path is None or not path.is_file():
        return None
    with Image.open(path) as image:
        return image.convert("RGBA")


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


def _clear(folder: Path) -> None:
    for path in sorted(folder.rglob("*"), reverse=True):
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            path.rmdir()
    if folder.is_dir():
        folder.rmdir()
