"""Score an imported Aiwake robot with the ``robot_capsule`` mouth profile.

The human matrix gates stay the record of the official contract. This profile
does not require a human lip, a nose-chin seat, or a profile view. A missing
expression counts when it is an explicit alias of a mouth that already exists.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from products.animind_core.matrix import contract, gates, pack

from . import mapping


def score(folder: Path, *, write: bool = True) -> dict[str, Any]:
    """Write ``matrix.json`` for a robot pack and return the record."""
    folder = Path(folder)
    found = pack.load(folder, eyes_track=False)
    official = gates.run(found)
    aliases = _aliases(folder)
    checks = _robot_checks(found, aliases)
    failed = [check for check in checks if not check["passed"]]
    views = {}
    for name, view in found.views.items():
        face = view.face
        views[contract.web_view(name)] = {
            "packView": name,
            "eyeLine": None if face is None else round(face.eye_line, 1),
            "chin": None if face is None else round(face.chin, 1),
            "face": None if face is None else round(face.height, 1),
            "mouth": None if face is None or face.mouth is None else [round(face.mouth[0], 1), round(face.mouth[1], 1)],
            "eyes": [] if face is None else [list(box) for box in face.eyes],
            "mouthScale": 1.0,
            "mouthOffset": [0.0, 0.0],
        }
    record = {
        "schema": contract.SCHEMA,
        "version": contract.VERSION,
        "name": found.name,
        "eyesTrack": False,
        "mouthProfile": mapping.ROBOT_PROFILE,
        "profileOptional": True,
        "ready": not failed,
        "failed": failed,
        "failedGates": sorted({check["gate"] for check in failed}),
        "checks": checks,
        "aliases": aliases,
        "views": views,
        "official": {
            "ready": all(check.passed for check in official),
            "failedGates": sorted({check.gate for check in official if not check.passed}),
        },
        "columns": contract.columns(),
    }
    if write:
        (folder / "matrix.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        character = _read(folder / "character.json")
        if character:
            character["status"] = "ready" if record["ready"] else "draft"
            character["ready"] = record["ready"]
            character["mouthProfile"] = mapping.ROBOT_PROFILE
            (folder / "character.json").write_text(json.dumps(character, indent=2), encoding="utf-8")
    return record


def _robot_checks(found: pack.Pack, aliases: dict[str, Any]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    missing_views = [name for name in mapping.ROBOT_VIEWS if name not in found.views]
    checks.append(_check(
        "views_complete", "pack", not missing_views,
        len(mapping.ROBOT_VIEWS) - len(missing_views), len(mapping.ROBOT_VIEWS),
        "" if not missing_views else "missing " + ", ".join(missing_views),
    ))
    brows_optional = _brows_absent(found)
    for name in mapping.ROBOT_VIEWS:
        view = found.views.get(name)
        if view is None:
            checks.append(_check("completeness", name, False, None, 0, "view missing"))
            continue
        gone = _missing_parts(view, brows_optional)
        checks.append(_check("completeness", name, not gone, len(gone), 0, ", ".join(gone)))
        checks.append(_mouth_capsule(view))
        checks.append(_mouth_on_head(view))
    return checks


def _missing_parts(view: pack.View, brows_optional: bool) -> list[str]:
    gone = [name for name in ("torso", "head", "eyes_half", "eyes_closed") if view.layer(name) is None]
    if not brows_optional:
        gone += [name for name in ("brow_left", "brow_right") if view.layer(name) is None]
    gone += [f"mouth_{code}" for code in contract.VISEMES if view.mouth(code) is None]
    for name in contract.EXPRESSION_ORDER:
        if view.mouth(name) is None:
            gone.append(f"rest_{name}")
    return gone


def _mouth_capsule(view: pack.View) -> dict[str, Any]:
    """A robot capsule passes when each required mouth is drawn. Lip colour is not required."""
    empty = []
    for code in contract.VISEMES:
        sprite = view.mouth(code)
        if sprite is None or not sprite.drawn:
            empty.append(f"mouth:{code}")
    for name in contract.EXPRESSION_ORDER:
        sprite = view.mouth(name)
        if sprite is None or not sprite.drawn:
            empty.append(f"expression:{name}")
    return _check(
        "mouth_capsule", view.name, not empty, len(empty), 0,
        "" if not empty else "undrawn " + ", ".join(empty), empty,
    )


def _mouth_on_head(view: pack.View) -> dict[str, Any]:
    """Each drawn mouth stays on the head plate. Human skin and lip margins do not apply."""
    head = view.layer("head")
    if head is None:
        return _check("mouth_inside", view.name, False, None, 0, "no head")
    mask = head.mask(view.size)
    outside = []
    for code in (*contract.VISEMES, *contract.EXPRESSION_ORDER):
        sprite = view.mouth(code)
        if sprite is None:
            continue
        drawn = sprite.mask(view.size)
        if drawn.any() and not (drawn & mask).any():
            outside.append(code)
    return _check(
        "mouth_inside", view.name, not outside, len(outside), 0,
        "" if not outside else "off the head: " + ", ".join(outside), outside,
    )


def _brows_absent(found: pack.Pack) -> bool:
    return all(
        view.layer("brow_left") is None and view.layer("brow_right") is None
        for view in found.views.values()
    )


def _aliases(folder: Path) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for name in mapping.ROBOT_VIEWS:
        doc = _read(folder / "views" / name / "view.json")
        aliases = doc.get("aliases")
        if isinstance(aliases, dict) and aliases:
            found[name] = aliases
    return found


def _check(gate: str, view: str, passed: bool, value: Any, limit: Any, note: str, marks: list[str] | None = None) -> dict[str, Any]:
    return {"gate": gate, "view": view, "passed": passed, "value": value, "limit": limit, "note": note, "marks": marks or []}


def _read(path: Path) -> dict[str, Any]:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}
