"""Score a puppet, repair what needs no image model, and decide ``ready``."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import contract, gates, pack, repair, sheet


def _record(found: pack.Pack, checks: list[gates.Check], steps: dict[str, list[str]]) -> dict[str, Any]:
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
        }
    return {
        "schema": contract.SCHEMA,
        "version": contract.VERSION,
        "name": found.name,
        "eyesTrack": found.eyes_track,
        "ready": not failed,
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
) -> dict[str, Any]:
    """Score ``folder``. With ``do_repair``, write the repaired pack under ``out`` and score that."""
    folder = Path(folder)
    found = pack.load(folder, eyes_track=eyes_track)
    steps: dict[str, list[str]] = {}
    if do_repair:
        found, steps = repair.repair(found)
        if out is not None and write:
            for name, view in found.views.items():
                repair.save_view(view, Path(out) / "views" / name)
    checks = gates.run(found)
    record = _record(found, checks, steps)
    problems = contract.problems(record)
    if problems:
        record["ready"] = False
        record["schemaProblems"] = problems
    if write:
        target = Path(out) if out is not None else folder
        target.mkdir(parents=True, exist_ok=True)
        (target / "matrix.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        sheet.build(found, checks, target / "matrix_sheet.png")
    return record


def after_generation(skin: Path, *, validated: bool = False) -> dict[str, Any] | None:
    """One-click QA. Validated art is scored as filed and is not rewritten."""
    skin = Path(skin)
    if not skin.is_dir():
        return None
    try:
        if validated:
            return settle(skin, do_repair=False, write=False)
        return settle(skin, skin / "matrix", do_repair=True)
    except (FileNotFoundError, OSError, ValueError):
        return None
