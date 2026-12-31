"""Copy Aiwake arena panoramas into an Animindly background catalog. No redraw."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from .catalog import BACKGROUNDS


def backgrounds_root(source: Path | None = None) -> Path | None:
    """``source`` is the Aiwake puppets folder, or ``shared_backgrounds`` itself."""
    if source is None:
        return None
    source = Path(source)
    if source.name == "shared_backgrounds" and source.is_dir():
        return source
    nested = source / "shared_backgrounds"
    return nested if nested.is_dir() else None


def import_backgrounds(source: Path, dest: Path) -> dict[str, Any]:
    """Copy each approved arena that is on disk. Missing files stay missing."""
    root = backgrounds_root(source)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    imported: list[dict[str, str]] = []
    missing: list[str] = []
    for row in BACKGROUNDS:
        src = None if root is None else root / row["file"]
        if src is None or not src.is_file():
            missing.append(row["id"])
            continue
        target = dest / row["file"]
        shutil.copy2(src, target)
        imported.append({"id": row["id"], "title": row["title"], "file": row["file"]})
    catalog = {
        "schema": "animind.backgrounds.v1",
        "source": "aiwake",
        "imported": imported,
        "missing": missing,
    }
    (dest / "catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    return catalog
