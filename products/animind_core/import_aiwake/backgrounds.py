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
    if source.name == "shared_backgrounds" and source.is_dir() and not source.is_symlink():
        return source
    nested = source / "shared_backgrounds"
    if nested.is_symlink() or not nested.is_dir():
        return None
    try:
        if not nested.resolve().is_relative_to(source.resolve()):
            return None
    except OSError:
        return None
    return nested


def import_backgrounds(source: Path, dest: Path) -> dict[str, Any]:
    """Copy each approved arena that is on disk. Missing files stay missing."""
    root = backgrounds_root(source)
    dest = Path(dest)
    if dest.is_symlink():
        raise ValueError(f"refusing to write {dest}: destination is a symlink")
    dest.mkdir(parents=True, exist_ok=True)
    imported: list[dict[str, str]] = []
    missing: list[str] = []
    for row in BACKGROUNDS:
        src = None if root is None else _safe_background(root, root / row["file"])
        if src is None:
            missing.append(row["id"])
            continue
        target = dest / row["file"]
        if target.is_symlink():
            raise ValueError(f"refusing to write {target}: destination is a symlink")
        shutil.copy2(src, target)
        imported.append({"id": row["id"], "title": row["title"], "file": row["file"]})
    catalog = {
        "schema": "animind.backgrounds.v1",
        "source": "aiwake",
        "imported": imported,
        "missing": missing,
    }
    catalog_path = dest / "catalog.json"
    if catalog_path.is_symlink():
        raise ValueError(f"refusing to write {catalog_path}: destination is a symlink")
    temporary = catalog_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    temporary.replace(catalog_path)
    return catalog


def _safe_background(root: Path, path: Path) -> Path | None:
    """A background must be a real file inside ``root``. Symlinks are rejected."""
    if path.is_symlink() or not path.is_file():
        return None
    try:
        resolved = path.resolve()
        base = root.resolve()
    except OSError:
        return None
    if not resolved.is_relative_to(base):
        return None
    return path
