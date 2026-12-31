"""Score a puppet, repair what needs no image model, and decide ``ready``."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from . import contract, gates, pack, repair, sheet

# Approved art is scored as filed. A repair may write a new folder, never these packs.
APPROVED_PACKS = frozenset({
    "albert_einstein", "albert_einstein_front", "albert_einstein_profile",
    "isaac_newton", "isaac_newton_front", "isaac_newton_profile",
})


def _approved_roots() -> list[Path]:
    """Canonical libraries. A folder is approved by where it sits, not by its name."""
    roots: list[Path] = []
    extra = os.environ.get("ANIMIND_APPROVED_PACKS")
    if extra:
        roots.append(Path(extra))
    try:
        from products.animind_core.characters import puppets_dir  # noqa: PLC0415
    except ImportError:
        puppets_dir = None
    if puppets_dir is not None:
        roots.append(puppets_dir())
    return roots


def approved(folder: Path) -> bool:
    """True only for the filed pack in an approved library, including its ``_front`` and ``_profile`` siblings."""
    folder = Path(folder).resolve()
    pack = folder if folder.name in APPROVED_PACKS else folder.parent
    if pack.name not in APPROVED_PACKS:
        return False
    for root in _approved_roots():
        try:
            if pack.parent == Path(root).resolve():
                return True
        except OSError:
            continue
    return False


def _inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _anchor(view: pack.View, tune: dict | None) -> dict[str, Any] | None:
    marks = gates.face_landmarks(view)
    if marks is None:
        return None
    scale, offset = repair.tune_of(tune, view.name)
    return {
        "nose": [round(marks["noseX"], 1), round(marks["noseY"], 1)],
        "chin": [round(marks["chinX"], 1), round(marks["chinY"], 1)],
        "seat": [round(marks["seatX"], 1), round(marks["seatY"], 1)],
        "width": round(marks["width"], 1),
        "tilt": round(marks["tilt"], 2),
        "scale": scale,
        "offset": [round(offset[0], 3), round(offset[1], 3)],
    }


def _record(found: pack.Pack, checks: list[gates.Check], steps: dict[str, list[str]], tune: dict | None = None) -> dict[str, Any]:
    failed = [check for check in checks if not check.passed]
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
            "mouthAnchor": _anchor(view, tune),
            "mouthScale": repair.tune_of(tune, name)[0],
            "mouthOffset": list(repair.tune_of(tune, name)[1]),
        }
    return {
        "schema": contract.SCHEMA,
        "version": contract.VERSION,
        "name": found.name,
        "eyesTrack": found.eyes_track,
        "profileOptional": bool(found.profile_optional),
        "ready": not failed,
        "status": "ready" if not failed else "review_required",
        "failed": [check.to_dict() for check in failed],
        "failedGates": sorted({check.gate for check in failed}),
        "checks": [check.to_dict() for check in checks],
        "repairs": steps,
        "views": views,
        "columns": contract.columns(),
    }


def settle(
    folder: Path,
    out: Path | None = None,
    *,
    do_repair: bool = False,
    eyes_track: bool | None = None,
    write: bool = True,
    reference: Path | None = None,
    tune: dict | None = None,
    source: Path | None = None,
) -> dict[str, Any]:
    """Score ``folder``. With ``do_repair``, write the repaired pack under ``out`` and score that."""
    folder = Path(folder)
    if do_repair and approved(folder):
        raise ValueError(f"{folder.name}: approved art is scored as filed; a repair writes a new pack only")
    if do_repair and write:
        target = Path(out) if out is not None else folder
        if _inside(target, folder):
            raise ValueError("a repair writes a new folder, not the source pack")
    found = pack.load(folder, eyes_track=eyes_track)
    compared = pack.load(source) if source is not None else (found if do_repair else None)
    steps: dict[str, list[str]] = {}
    if do_repair:
        found, steps = repair.repair(found, tune)
        if out is not None and write:
            for name, view in found.views.items():
                repair.save_view(view, Path(out) / "views" / name)
    checks = gates.run(found, None if reference is None else pack.load(reference), compared)
    record = _record(found, checks, steps, tune)
    problems = contract.problems(record)
    if problems:
        record["ready"] = False
        record["schemaProblems"] = problems
    if write:
        target = Path(out) if out is not None else folder
        target.mkdir(parents=True, exist_ok=True)
        (target / "matrix.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        sheet.build(found, checks, target / "matrix_sheet.png")
        sheet.mouth_zooms(found, target)
    return record


def generation_failures(report: dict[str, Any] | None) -> list[str]:
    """A missing matrix report is a failed generation. The error stays on the report."""
    if not report:
        return ["matrix_missing"]
    if report.get("ready"):
        return []
    gates_failed = list(report.get("failedGates") or ["failed"])
    return [f"matrix_{gate}" for gate in gates_failed]


def after_generation(skin: Path, *, validated: bool = False) -> dict[str, Any]:
    """One-click QA. Validated art is scored as filed. A new pack is placed and repaired beside the skin."""
    skin = Path(skin)
    if not skin.is_dir():
        return {
            "schema": contract.SCHEMA, "version": contract.VERSION, "ready": False,
            "failedGates": ["missing_pack"], "note": f"{skin} is missing",
        }
    try:
        if validated or approved(skin):
            return settle(skin, do_repair=False, write=False)
        # Sibling folder: the repair must not land inside the source pack.
        return settle(skin, skin.parent / f"{skin.name}__matrix", do_repair=True)
    except (FileNotFoundError, OSError, ValueError) as exc:
        return {
            "schema": contract.SCHEMA, "version": contract.VERSION, "ready": False,
            "failedGates": ["matrix_error"], "note": str(exc),
        }
