"""Matte backends for Animind CORE.

``ANIMIND_MATTE_PROVIDER`` selects the backend:

- ``auto`` (default, also when unset): fal, then Replicate, when the key and a
  published price exist, else ``chroma``. A hosted call that fails continues
  with ``chroma``. If a picture has no flat backdrop to key, Gemini
  segmentation is tried for that picture. It never picks ``local``.
- ``fal``: ``POST https://fal.run/fal-ai/birefnet`` with ``FAL_KEY``.
- ``replicate``: Replicate ``men1scus/birefnet`` with ``REPLICATE_API_TOKEN``.
- ``chroma``: free key on the flat magenta backdrop every rig prompt asks for.
- ``gemini``: Gemini Flash image segmentation with ``GEMINI_API_KEY``. One paid
  image per view, and a redrawn mask is less exact than the key.
- ``local``: in-process / isolated rembg BiRefNet, only when asked.

Hosted calls use standard HTTP, a strict timeout, and the fail-closed spend
guard. A missing key is a named error. Only ``auto`` falls back; a provider
named explicitly never switches to another one.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .spend.prices import lookup

_LOG = logging.getLogger("animind_core")
PROVIDERS = ("auto", "fal", "replicate", "gemini", "chroma", "local")
# A bust on a clean key fills roughly half the frame. Outside this share the
# backdrop was not flat, or the key ate the character.
CHROMA_COVERAGE = (0.10, 0.92)
FAL_ENDPOINT = "https://fal.run/fal-ai/birefnet"
FAL_MODEL = "fal-ai/birefnet"
REPLICATE_PREDICTIONS = "https://api.replicate.com/v1/predictions"
REPLICATE_MODEL = "men1scus/birefnet"
# Pinned version from the official Replicate model page for men1scus/birefnet.
REPLICATE_VERSION = "f74986db0355b58403ed20963af156525e2891ea3c2d499bfbfb2a28cd87c5d7"
GEMINI_MODEL = "gemini-2.5-flash-image"
GEMINI_SEGMENT_PROMPT = (
    "Segment the foreground subject in this image. Return a PNG the same size. "
    "Keep the subject pixels unchanged. Replace every background pixel with pure black #000000. "
    "Do not add text, borders, or a new backdrop colour."
)
_GEMINI_RATIOS = ("1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9")
_HOSTED = {"fal": ("FAL_KEY", FAL_MODEL), "replicate": ("REPLICATE_API_TOKEN", REPLICATE_MODEL)}
_DEFAULT_TIMEOUT_S = 180.0
_POLL_S = 0.4


class MatteError(RuntimeError):
    """Hosted or local matte failed. The message names the missing setting or the provider fault."""


def configured_provider() -> str:
    raw = (os.getenv("ANIMIND_MATTE_PROVIDER") or "auto").strip().lower() or "auto"
    if raw not in PROVIDERS:
        raise MatteError("ANIMIND_MATTE_PROVIDER must be auto, fal, replicate, gemini, chroma, or local")
    return raw


def resolve_provider() -> str:
    """The backend that cuts first. Auto never selects local BiRefNet."""
    requested = configured_provider()
    return str(describe()["active"]) if requested == "auto" else requested


def describe() -> dict[str, Any]:
    """Requested and active backend for ``/v1/health``. Names settings, never values."""
    try:
        requested = configured_provider()
    except MatteError as exc:
        return {"requested": "invalid", "active": None, "paid": False, "reason": str(exc)}
    if requested != "auto":
        missing = _missing(requested)
        return {
            "requested": requested, "active": None if missing else requested,
            "paid": requested in {*_HOSTED, "gemini"}, "reason": f"{missing} is not set" if missing else None,
        }
    reasons = []
    for name, (_key, model) in _HOSTED.items():
        missing = _missing(name)
        if missing is None and lookup(name, model) is not None:
            return {"requested": "auto", "active": name, "paid": True, "reason": None}
        reasons.append(f"{missing} is not set" if missing else f"no published price for {model}")
    return {"requested": "auto", "active": "chroma", "paid": False, "reason": "; ".join(reasons)}


def _missing(provider: str) -> str | None:
    """Name of the unset secret a paid provider needs."""
    if provider == "gemini":
        return None if _gemini_key() else "GEMINI_API_KEY"
    key = _HOSTED.get(provider, (None, None))[0]
    return key if key and not (os.getenv(key) or "").strip() else None


def timeout_s() -> float:
    raw = (os.getenv("ANIMIND_MATTE_TIMEOUT_S") or str(int(_DEFAULT_TIMEOUT_S))).strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise MatteError("ANIMIND_MATTE_TIMEOUT_S must be a positive number of seconds") from exc
    if value <= 0:
        raise MatteError("ANIMIND_MATTE_TIMEOUT_S must be positive")
    return value


def open_matte() -> Any:
    """Return the matte callable selected by ``ANIMIND_MATTE_PROVIDER``."""
    name = configured_provider()
    if name == "local":
        from .rig import BiRefNetMatte  # noqa: PLC0415

        return BiRefNetMatte()
    if name == "chroma":
        return ChromaMatte()
    if name == "gemini":
        return GeminiMatte()
    if name == "auto":
        active = resolve_provider()
        return AutoMatte(HostedMatte(active) if active in _HOSTED else None)
    return HostedMatte(name)


class ChromaMatte:
    """Local key on the flat backdrop. No model, no network, no cost."""

    def __init__(self) -> None:
        self.warnings: list[str] = []

    def __call__(self, image: Image.Image) -> Image.Image:
        from animation.parametric.factory.rigger import chroma_key_cutout  # noqa: PLC0415

        from .spend.guard import note_unbilled  # noqa: PLC0415

        note_unbilled(provider="local", model="chroma-key", operation="matte", reason="local")
        cut = chroma_key_cutout(image.convert("RGBA"))
        coverage = float((np.asarray(cut.getchannel("A")) > 127).mean())
        low, high = CHROMA_COVERAGE
        if not low <= coverage <= high:
            self.warnings.append(f"chroma key kept {coverage:.0%} of the frame")
        return cut

    def report(self) -> dict[str, Any]:
        return {"provider": "chroma", "warnings": list(self.warnings)}

    def close(self) -> None:
        return None


class AutoMatte:
    """Cuts every view with what is available. A provider fault never loses the character."""

    def __init__(self, hosted: HostedMatte | None) -> None:
        self.hosted = hosted
        self.chroma = ChromaMatte()
        self.used: list[str] = []
        self.faults: list[str] = []

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.hosted is not None:
            cut = self._attempt(self.hosted, self.hosted.provider, image)
            if cut is not None:
                return cut
            self.hosted = None  # a provider that failed is not asked again for this character
        flagged = len(self.chroma.warnings)
        cut = self.chroma(image)
        if len(self.chroma.warnings) > flagged and _gemini_key():
            segmented = self._attempt(GeminiMatte(), "gemini", image)
            if segmented is not None:
                self.chroma.warnings.pop()
                return segmented
        self._note("chroma")
        return cut

    def _attempt(self, matte: Any, name: str, image: Image.Image) -> Image.Image | None:
        from .spend.guard import SpendDenied  # noqa: PLC0415

        try:
            cut = matte(image)
        except (MatteError, SpendDenied) as exc:
            _LOG.warning("%s matte failed (%s)", name, exc)
            self.faults.append(f"{name}: {exc}")
            return None
        self._note(name)
        return cut

    def _note(self, name: str) -> None:
        if name not in self.used:
            self.used.append(name)

    def report(self) -> dict[str, Any]:
        out: dict[str, Any] = {"provider": "+".join(self.used), "warnings": list(self.chroma.warnings)}
        return out | ({"faults": list(self.faults)} if self.faults else {})

    def close(self) -> None:
        return None


class GeminiMatte:
    """RGBA matte from a plate where Gemini painted the background black."""

    def __init__(self) -> None:
        if not _gemini_key():
            raise MatteError("GEMINI_API_KEY is not set")

    def __call__(self, image: Image.Image) -> Image.Image:
        return _gemini_cut(image)

    def report(self) -> dict[str, Any]:
        return {"provider": "gemini", "warnings": []}

    def close(self) -> None:
        return None


class HostedMatte:
    """Callable RGBA matte backed by fal.ai or Replicate BiRefNet."""

    def __init__(self, provider: str) -> None:
        if provider not in {"fal", "replicate"}:
            raise MatteError("a hosted matte is fal or replicate")
        self.provider = provider
        self._cuts: dict[str, Image.Image] = {}
        self._require_key()

    def __call__(self, image: Image.Image) -> Image.Image:
        png = _png_bytes(image)
        # A QA retry cuts the same picture again. It is not a second paid call.
        digest = hashlib.sha256(png).hexdigest()
        if digest not in self._cuts:
            cut = _fal_cut(png) if self.provider == "fal" else _replicate_cut(png)
            self._cuts[digest] = cut.convert("RGBA")
        return self._cuts[digest].copy()

    def report(self) -> dict[str, Any]:
        return {"provider": self.provider, "warnings": []}

    def close(self) -> None:
        return None

    def _require_key(self) -> None:
        if self.provider == "fal" and not _fal_key():
            raise MatteError("FAL_KEY is not set")
        if self.provider == "replicate" and not _replicate_token():
            raise MatteError("REPLICATE_API_TOKEN is not set")


def _fal_key() -> str:
    return (os.getenv("FAL_KEY") or "").strip()


def _replicate_token() -> str:
    return (os.getenv("REPLICATE_API_TOKEN") or "").strip()


def _gemini_key() -> str:
    return (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()


def _png_bytes(image: Image.Image) -> bytes:
    payload = io.BytesIO()
    image.convert("RGB").save(payload, format="PNG")
    return payload.getvalue()


def _data_uri(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _fal_cut(png: bytes) -> Image.Image:
    key = _fal_key()
    if not key:
        raise MatteError("FAL_KEY is not set")
    timeout = timeout_s()
    body = {
        "image_url": _data_uri(png),
        "sync_mode": True,
        "output_format": "png",
        "model": "General Use (Light)",
    }
    headers = {"Authorization": f"Key {key}", "Content-Type": "application/json"}
    payload = _guarded_json(
        provider="fal",
        model=FAL_MODEL,
        timeout=timeout,
        url=FAL_ENDPOINT,
        headers=headers,
        body=body,
    )
    image = payload.get("image") if isinstance(payload, dict) else None
    url = image.get("url") if isinstance(image, dict) else None
    if not url:
        raise MatteError("fal.ai BiRefNet returned no image url")
    return _image_from_url(str(url), timeout=timeout, headers=None)


def _replicate_cut(png: bytes) -> Image.Image:
    token = _replicate_token()
    if not token:
        raise MatteError("REPLICATE_API_TOKEN is not set")
    timeout = timeout_s()
    version = (os.getenv("ANIMIND_REPLICATE_BIREFNET_VERSION") or REPLICATE_VERSION).strip()
    body = {
        "version": version,
        "input": {"image": _data_uri(png), "resolution": ""},
    }
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Prefer": "wait",
    }
    payload = _guarded_json(
        provider="replicate",
        model=REPLICATE_MODEL,
        timeout=timeout,
        url=REPLICATE_PREDICTIONS,
        headers=headers,
        body=body,
    )
    payload = _replicate_wait(payload, headers=headers, timeout=timeout)
    output = payload.get("output") if isinstance(payload, dict) else None
    url = output[0] if isinstance(output, list) and output else output
    if not url:
        raise MatteError("Replicate BiRefNet returned no output url")
    return _image_from_url(str(url), timeout=timeout, headers=None)


def _gemini_cut(image: Image.Image) -> Image.Image:
    from products.aiwake.animator.factory.create_puppet import generate_character_image  # noqa: PLC0415

    from .image_models import ledger_cap  # noqa: PLC0415
    from .spend.guard import billable  # noqa: PLC0415

    source = image.convert("RGB")
    picture = hashlib.sha256(source.tobytes()).hexdigest()
    with tempfile.TemporaryDirectory(prefix="animind-matte-") as tmp:
        reference, plate = Path(tmp) / "source.png", Path(tmp) / "plate.png"
        source.save(reference, format="PNG")
        with billable(
            provider="google", model=GEMINI_MODEL, operation="matte",
            prompt=f"{GEMINI_SEGMENT_PROMPT}\nimage-sha256:{picture}", images=1,
        ) as attempt, ledger_cap():
            attempt.mark_sent()
            try:
                generate_character_image(
                    GEMINI_SEGMENT_PROMPT, plate, aspect_ratio=_nearest_ratio(source.size),
                    reference_path=reference, external_spend_guard=True,
                    on_usage=lambda usage: attempt.observe(
                        images=1, input_tokens=getattr(usage, "prompt_token_count", None),
                    ),
                )
            except Exception as exc:
                raise MatteError(f"Gemini segmentation failed: {type(exc).__name__}") from exc
        with Image.open(plate) as painted:
            return _apply_black_mask(source, painted.convert("RGB"))


def _nearest_ratio(size: tuple[int, int]) -> str:
    """A plate in another shape would be stretched over the picture and miss its outline."""
    def distance(ratio: str) -> float:
        w, h = ratio.split(":")
        return abs(int(w) / int(h) - size[0] / size[1])

    return min(_GEMINI_RATIOS, key=distance)


def _apply_black_mask(source: Image.Image, plate: Image.Image) -> Image.Image:
    """Source pixels, transparent where the plate is black and connected to the frame edge."""
    import cv2  # noqa: PLC0415

    luma = np.asarray(plate.resize(source.size, Image.Resampling.BILINEAR).convert("L"))
    _count, labels = cv2.connectedComponents((luma <= 12).astype(np.uint8), connectivity=4)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    background = np.isin(labels, edge[edge > 0])  # black ink inside the subject stays opaque
    out = source.convert("RGBA")
    out.putalpha(Image.fromarray(np.where(background, 0, 255).astype(np.uint8)))
    return out


def _replicate_wait(payload: dict[str, Any], *, headers: dict[str, str], timeout: float) -> dict[str, Any]:
    status = str(payload.get("status") or "")
    if status in {"", "succeeded"}:
        if payload.get("error"):
            raise MatteError(f"Replicate BiRefNet failed: {str(payload['error'])[:200]}")
        return payload
    if status in {"failed", "canceled"}:
        detail = payload.get("error") or status
        raise MatteError(f"Replicate BiRefNet failed: {str(detail)[:200]}")
    get_url = ((payload.get("urls") or {}) if isinstance(payload.get("urls"), dict) else {}).get("get")
    if not get_url:
        raise MatteError("Replicate BiRefNet returned no poll url")
    deadline = time.monotonic() + timeout
    import httpx  # noqa: PLC0415

    while time.monotonic() < deadline:
        remaining = max(0.1, deadline - time.monotonic())
        try:
            response = httpx.get(str(get_url), headers=headers, timeout=remaining)
        except httpx.TimeoutException as exc:
            raise MatteError(f"Replicate BiRefNet timed out after {timeout:g}s") from exc
        except httpx.HTTPError as exc:
            raise MatteError(f"Replicate BiRefNet poll failed: {type(exc).__name__}") from exc
        if response.status_code >= 400:
            raise MatteError(f"Replicate BiRefNet poll HTTP {response.status_code}")
        payload = _json_body(response, "Replicate")
        status = str(payload.get("status") or "")
        if status == "succeeded":
            return payload
        if status in {"failed", "canceled"}:
            detail = payload.get("error") or status
            raise MatteError(f"Replicate BiRefNet failed: {str(detail)[:200]}")
        time.sleep(min(_POLL_S, max(0.0, deadline - time.monotonic())))
    raise MatteError(f"Replicate BiRefNet timed out after {timeout:g}s")


def _guarded_json(
    *,
    provider: str,
    model: str,
    timeout: float,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
) -> dict[str, Any]:
    import httpx  # noqa: PLC0415

    from .spend.guard import billable  # noqa: PLC0415

    # The ledger tells attempts apart by prompt. Without one, the second view of a
    # character would look like a replay of the first and be refused.
    picture = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    with billable(
        provider=provider, model=model, operation="matte", prompt=f"image-sha256:{picture}", images=1,
    ) as attempt:
        limit = attempt.timeout(timeout)
        attempt.mark_sent()
        try:
            response = httpx.post(url, headers=headers, json=body, timeout=limit)
        except httpx.TimeoutException as exc:
            raise MatteError(f"{provider} BiRefNet timed out after {limit:g}s") from exc
        except httpx.HTTPError as exc:
            raise MatteError(f"{provider} BiRefNet request failed: {type(exc).__name__}") from exc
        if response.status_code >= 400:
            raise MatteError(f"{provider} BiRefNet HTTP {response.status_code}")
        payload = _json_body(response, provider)
        attempt.observe(images=1)
        return payload


def _json_body(response: Any, provider: str) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError as exc:
        raise MatteError(f"{provider} BiRefNet returned non-JSON") from exc
    if not isinstance(payload, dict):
        raise MatteError(f"{provider} BiRefNet returned a non-object JSON body")
    return payload


def _image_from_url(url: str, *, timeout: float, headers: dict[str, str] | None) -> Image.Image:
    if url.startswith("data:"):
        return _image_from_data_uri(url)
    import httpx  # noqa: PLC0415

    try:
        response = httpx.get(url, headers=headers, timeout=timeout)
    except httpx.TimeoutException as exc:
        raise MatteError(f"BiRefNet result download timed out after {timeout:g}s") from exc
    except httpx.HTTPError as exc:
        raise MatteError(f"BiRefNet result download failed: {type(exc).__name__}") from exc
    if response.status_code >= 400:
        raise MatteError(f"BiRefNet result download HTTP {response.status_code}")
    try:
        image = Image.open(io.BytesIO(response.content))
        image.load()
    except OSError as exc:
        raise MatteError("BiRefNet result was not a readable image") from exc
    return image.convert("RGBA")


def _image_from_data_uri(url: str) -> Image.Image:
    try:
        _header, encoded = url.split(",", 1)
        raw = base64.b64decode(encoded)
        image = Image.open(io.BytesIO(raw))
        image.load()
    except (ValueError, OSError) as exc:
        raise MatteError("BiRefNet result data URI was not a readable image") from exc
    return image.convert("RGBA")
