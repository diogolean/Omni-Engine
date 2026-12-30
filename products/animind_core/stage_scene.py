"""Stage scenery for a debate.

The plate id is the core's built-in map. A new painting, when it is allowed,
is ``products.aiwake.animator.factory.create_environment.create_environment``.
This module does not redraw that prompt or that painter.

Gemini runs only when every gate is open: trusted admin (the route), the
``ANIMIND_SCENE_GEMINI`` flag, ``ANIMIND_GENERATION=1``, a Gemini key, a
published image rate, and an open spend frame. Any closed gate returns the
fixture plate and does not import the painter.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from . import preview, settings

_PAINTER = "products.aiwake.animator.factory.create_environment"
_IMAGE_MODEL = "gemini-2.5-flash-image"
_BENCHMARKS = {"aiwake_arena_panorama_v2", "aiwake_arena_panorama_v3"}


def gemini_key() -> str:
    return (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()


def gemini_ready() -> bool:
    """Flag, generation switch, and a key. This does not talk to a provider."""
    if os.getenv("ANIMIND_SCENE_GEMINI") != "1":
        return False
    if os.getenv("ANIMIND_GENERATION") != "1":
        return False
    return bool(gemini_key())


def image_price_published() -> bool:
    from .spend.prices import lookup  # noqa: PLC0415

    return lookup("google", _IMAGE_MODEL) is not None


def ledger_open() -> bool:
    """True only inside a spend frame that is allowed to call a provider."""
    from .spend.guard import current  # noqa: PLC0415

    frame = current()
    return frame is not None and frame.block is None and frame.limits is not None


def fixture(body: dict[str, Any] | None) -> dict[str, Any]:
    """Nearest built-in plate. No image call and no painter import."""
    mapped = _mapped(body if isinstance(body, dict) else {})
    return {
        "scenario": mapped,
        "source": "fixture",
        "preview": True,
        "live": False,
        "imageUrl": None,
    }


def preview_plates(
    body: dict[str, Any] | None,
    *,
    template: str = "solo",
    places: list[float] | None = None,
):
    """Parallax plates for a preview render. Fixture scenery only: no painter."""
    from . import illustrated_scene  # noqa: PLC0415

    payload = body if isinstance(body, dict) else {}
    scenario = str(payload.get("scenario") or "")
    if scenario not in {"studio", "classroom", "arena", "space", "agora"}:
        scenario = str(fixture(payload).get("scenario") or "studio")
    spots = places if places else [0.5]
    return illustrated_scene.preview_plates(scenario, template, spots)


def resolve(body: dict[str, Any] | None, *, admin: bool) -> dict[str, Any]:
    """Fixture unless this process is allowed to paint."""
    if not admin or not gemini_ready() or not image_price_published() or not ledger_open():
        return fixture(body)
    return _generate(body if isinstance(body, dict) else {}, base_url="")


def generate(body: dict[str, Any], *, base_url: str) -> dict[str, Any]:
    """Paint one plate. Callers must already be inside an open spend frame."""
    if not gemini_ready() or not image_price_published() or not ledger_open():
        return fixture(body)
    return _generate(body, base_url=base_url)


def _generate(body: dict[str, Any], *, base_url: str) -> dict[str, Any]:
    prompt = str(body.get("prompt") or body.get("theme") or "").strip() or "empty debate hall"
    theme_id = "stage_" + hashlib.sha256(prompt.encode()).hexdigest()[:16]
    if theme_id in _BENCHMARKS:
        return fixture(body)
    root = settings.data_dir() / "stage"
    painted = _paint(theme_id, prompt, root)
    path = Path(str(painted.get("path") or ""))
    try:
        relative = path.resolve().relative_to(settings.data_dir().resolve()).as_posix()
    except ValueError:
        return fixture(body)
    if path.suffix.lower() != ".png" or not path.is_file():
        return fixture(body)
    url = f"{base_url.rstrip('/')}/v1/files/{relative}" if base_url else f"/v1/files/{relative}"
    return {
        "scenario": _mapped(body),
        "source": "core",
        "preview": False,
        "live": False,
        "imageUrl": url,
    }


def _paint(theme_id: str, prompt: str, puppets_dir: Path) -> dict[str, Any]:
    """The Aiwake painter. Importing it is the paid path."""
    from products.aiwake.animator.factory.create_environment import create_environment  # noqa: PLC0415

    return create_environment(
        theme_id=theme_id,
        prompt=prompt,
        puppets_dir=puppets_dir,
        output_size=(1280, 720),
    )


def _mapped(body: dict[str, Any]) -> str:
    raw_names = body.get("characterNames")
    names = [str(item) for item in raw_names][:6] if isinstance(raw_names, list) else []
    prompt = str(body.get("prompt") or body.get("theme") or "").strip()
    mode = "prompt" if prompt else "auto"
    try:
        mapped = preview.resolve_scenario({"mode": mode, "characterNames": names, "prompt": prompt})
    except ValueError:
        return "studio"
    scenario = str(mapped.get("scenario") or "studio")
    if scenario not in {"studio", "classroom", "arena", "space", "agora"}:
        return "studio"
    return scenario
