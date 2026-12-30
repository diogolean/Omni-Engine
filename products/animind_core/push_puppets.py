"""Install finished puppet packs in the CORE Blob store.

    ANIMIND_SERVERLESS=1 BLOB_READ_WRITE_TOKEN=<core store token> \\
        python -m products.animind_core.push_puppets <packs> <core url> <id>...

``<packs>`` holds one folder per id. The source is only read. Work in progress
(old previews, plate candidates) stays behind, and the record gets URLs of the
CORE that will serve it. ``--check`` stops before the upload and needs no token.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

from . import objects, puppet_v3, rig, settings

_WORKING = shutil.ignore_patterns("prev[0-9]*", "try[0-9]*", "plates_v*", ".*")


def stage(source: Path, base_url: str) -> Path:
    """A checked copy of ``source`` in this data directory, ready to push."""
    key = source.name
    if not re.fullmatch(r"[a-z0-9_]{1,48}", key) or rig.rejected_plate(source):
        raise ValueError(f"{key}: not an accepted puppet")
    if any(path.is_symlink() for path in source.rglob("*")):
        raise ValueError(f"{key}: symlink")
    skin = settings.data_dir() / "assets" / "puppets" / key
    shutil.copytree(source, skin, ignore=_WORKING)
    record = json.loads((skin / "character.json").read_text(encoding="utf-8"))
    if record.get("id") != key or record.get("status") != "ready" or not rig._einstein_views_ready(skin):
        raise ValueError(f"{key}: incomplete puppet")

    def url(path: Path) -> str:
        return f"{base_url.rstrip('/')}/v1/files/puppets/{key}/{path.relative_to(skin).as_posix()}"

    record["views"] = {
        name: puppet_v3.publish_view(skin / "views" / name, url)
        for name in ("front", "left", "right", "profile")
        if puppet_v3.saved_view_ready(skin / "views" / name)
    }
    record["imageUrl"] = url(skin / "character.png")
    (skin / "character.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return skin


def push(packs: Path, base_url: str, ids: list[str], *, check: bool = False,
         say: Callable[[str], None] = print) -> None:
    """Check every pack first, then upload. A bad pack uploads nothing."""
    if not check and not objects.configured():
        raise SystemExit("set ANIMIND_SERVERLESS=1 and BLOB_READ_WRITE_TOKEN of the CORE store")
    previous = os.environ.get("ANIMIND_DATA_DIR")
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["ANIMIND_DATA_DIR"] = tmp
        try:
            staged = [stage(packs / key, base_url) for key in ids]
            for skin in staged:
                size = sum(path.stat().st_size for path in skin.rglob("*") if path.is_file())
                if not check:
                    objects.push_character(skin)
                say(f"{'checked' if check else 'uploaded'} {skin.name} ({size / 1e6:.1f} MB)")
        finally:
            if previous is None:
                os.environ.pop("ANIMIND_DATA_DIR", None)
            else:
                os.environ["ANIMIND_DATA_DIR"] = previous


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("packs", type=Path)
    parser.add_argument("core_url")
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    push(args.packs, args.core_url, args.ids, check=args.check)


if __name__ == "__main__":
    main()
