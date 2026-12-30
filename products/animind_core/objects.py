"""Vercel Blob copy of generated files, so any instance can serve them.

Active only with ``ANIMIND_SERVERLESS=1``. The local data directory stays the
working copy. A character is stored as one archive because it is over a hundred
small PNGs and Blob bills each upload. Ownership is checked by
:mod:`products.animind_core.owner` before a file is restored.
"""
from __future__ import annotations

import io
import mimetypes
import os
import shutil
import tarfile
import tempfile
from pathlib import Path

from . import serverless, settings

PREFIX = "animind-core"
# Overwritten paths (a redrawn front view) must not stay in the Blob cache for a month.
_CACHE_S = 60


class BlobStore:
    """``vercel-blob`` SDK. It reads the OIDC token or ``BLOB_READ_WRITE_TOKEN`` itself."""

    def __init__(self) -> None:
        self.access = "public" if (os.getenv("ANIMIND_BLOB_ACCESS") or "").strip() == "public" else "private"

    def put(self, name: str, body: bytes, content_type: str) -> None:
        from vercel.blob import sync as blob  # noqa: PLC0415

        blob.put_blob(
            name, body, access=self.access, content_type=content_type,
            allow_overwrite=True, cache_control_max_age=_CACHE_S,
        )

    def get(self, name: str) -> bytes | None:
        from vercel.blob import sync as blob  # noqa: PLC0415

        try:
            return blob.get_blob(name, access=self.access).body
        except blob.BlobNotFoundError:
            return None


def configured() -> bool:
    return serverless.enabled() and any(
        (os.getenv(name) or "").strip() for name in ("BLOB_READ_WRITE_TOKEN", "BLOB_STORE_ID")
    )


def store() -> BlobStore:
    return BlobStore()


def _relative(path: Path) -> Path:
    return path.resolve().relative_to(settings.data_dir().resolve())


def _character_dir(relative: Path) -> Path | None:
    """``assets/puppets/<id>`` or ``users/<owner>/puppets/<id>`` for a path inside one."""
    parts = relative.parts
    for depth, head in ((2, ("assets", "puppets")), (3, ("users", None, "puppets"))):
        if len(parts) > depth and all(want in (None, got) for want, got in zip(head, parts)):
            return Path(*parts[: depth + 1])
    return None


def push_file(path: Path) -> None:
    if not configured() or not path.is_file():
        return
    kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    store().put(f"{PREFIX}/files/{_relative(path).as_posix()}", path.read_bytes(), kind)


def push_character(skin: Path) -> None:
    if not configured() or not skin.is_dir():
        return
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w") as archive:  # PNGs do not shrink further
        archive.add(skin, arcname=".")
    store().put(f"{PREFIX}/{_relative(skin).as_posix()}.tar", payload.getvalue(), "application/x-tar")


def restore(path: Path) -> bool:
    """Bring ``path`` back from Blob when this instance does not have it."""
    if path.is_file():
        return True
    if not configured():
        return False
    relative = _relative(path)
    character = _character_dir(relative)
    if character is None:
        body = store().get(f"{PREFIX}/files/{relative.as_posix()}")
        if body is None:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as part:
            part.write(body)
        Path(part.name).replace(path)
        return True
    skin = settings.data_dir() / character
    if (skin / "character.json").is_file():
        return False
    body = store().get(f"{PREFIX}/{character.as_posix()}.tar")
    if body is None:
        return False
    skin.parent.mkdir(parents=True, exist_ok=True)
    unpacked = Path(tempfile.mkdtemp(dir=skin.parent, prefix=".restore-"))
    try:
        with tarfile.open(fileobj=io.BytesIO(body)) as archive:
            archive.extractall(unpacked, filter="data")
        try:
            unpacked.replace(skin)
        except OSError:  # another request restored it first
            if not (skin / "character.json").is_file():
                raise
    finally:
        shutil.rmtree(unpacked, ignore_errors=True)
    return path.is_file()
