"""Hosted and fallback matte adapters for Animind CORE.

``ANIMIND_MATTE_PROVIDER`` selects the backend:

- unset or ``auto`` (default): fal if ``FAL_KEY`` is set, else Replicate if
  ``REPLICATE_API_TOKEN`` is set, else Gemini segmentation if
  ``GEMINI_API_KEY`` / ``GOOGLE_API_KEY`` is set, else the existing chroma
  cut-out. Auto never loads local BiRefNet.
- ``fal``: ``POST https://fal.run/fal-ai/birefnet`` with ``FAL_KEY``.
- ``replicate``: Replicate ``men1scus/birefnet`` with ``REPLICATE_API_TOKEN``.
- ``gemini``: Gemini Flash image segmentation with ``GEMINI_API_KEY``.
- ``chroma``: the existing non-BiRefNet chroma key.
- ``local``: in-process / isolated rembg BiRefNet, only when asked.

Paid calls use standard HTTP or the guarded Gemini client, a strict timeout,
and the fail-closed spend guard. Spend denials are not swallowed into chroma.
"""
from __future__ import annotations

import base64
import io
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image

PROVIDERS = ("auto", "fal", "replicate", "gemini", "chroma", "local")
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
_DEFAULT_TIMEOUT_S = 180.0
_POLL_S = 0.4
_PROVIDER_HELP = "ANIMIND_MATTE_PROVIDER must be auto, fal, replicate, gemini, chroma, or local"


class MatteError(RuntimeError):
    """Hosted or local matte failed. The message names the missing setting or the provider fault."""


def configured_provider() -> str:
    raw = (os.getenv("ANIMIND_MATTE_PROVIDER") or "auto").strip().lower()
    return raw or "auto"


def resolve_provider() -> str:
    """Pick the backend that will actually run. Auto never selects local BiRefNet."""
    raw = configured_provider()
    if raw not in PROVIDERS:
        raise MatteError(_PROVIDER_HELP)
    if raw != "auto":
        return raw
    if _fal_key():
        return "fal"
    if _replicate_token():
        return "replicate"
    if _gemini_key():
        return "gemini"
    return "chroma"


def provider_name() -> str:
    """Resolved backend name, for health and callers that used to read the env default."""
    return resolve_provider()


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
    name = resolve_provider()
    if name == "local":
        from .rig import BiRefNetMatte  # noqa: PLC0415

        return BiRefNetMatte()
    if name == "gemini":
        return GeminiMatte()
    if name == "chroma":
        return ChromaMatte()
    return HostedMatte(name)


class HostedMatte:
    """Callable RGBA matte backed by fal.ai or Replicate BiRefNet."""

    def __init__(self, provider: str) -> None:
        if provider not in {"fal", "replicate"}:
            raise MatteError(_PROVIDER_HELP)
        self.provider = provider
        self._require_key()

    def __call__(self, image: Image.Image) -> Image.Image:
        png = _png_bytes(image)
        if self.provider == "fal":
            cut = _fal_cut(png)
        else:
            cut = _replicate_cut(png)
        return cut.convert("RGBA")

    def close(self) -> None:
        return None

    def _require_key(self) -> None:
        if self.provider == "fal" and not _fal_key():
            raise MatteError("FAL_KEY is not set")
        if self.provider == "replicate" and not _replicate_token():
            raise MatteError("REPLICATE_API_TOKEN is not set")


class GeminiMatte:
    """Callable RGBA matte that asks Gemini Flash image to segment the subject."""

    def __init__(self) -> None:
        if not _gemini_key():
            raise MatteError("GEMINI_API_KEY is not set")

    def __call__(self, image: Image.Image) -> Image.Image:
        return _gemini_cut(image).convert("RGBA")

    def close(self) -> None:
        return None


class ChromaMatte:
    """Existing non-BiRefNet chroma key. Used when auto has no hosted key."""

    def __call__(self, image: Image.Image) -> Image.Image:
        return _chroma_cut(image).convert("RGBA")

    def close(self) -> None:
        return None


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
    if not _gemini_key():
        raise MatteError("GEMINI_API_KEY is not set")
    from products.aiwake.animator.factory.create_puppet import generate_character_image  # noqa: PLC0415

    from .spend.guard import billable  # noqa: PLC0415

    source = image.convert("RGB")
    with tempfile.TemporaryDirectory(prefix="animind-matte-") as tmp:
        ref = Path(tmp) / "source.png"
        dest = Path(tmp) / "mask.png"
        source.save(ref, format="PNG")
        with billable(
            provider="google",
            model=GEMINI_MODEL,
            operation="matte",
            prompt=GEMINI_SEGMENT_PROMPT,
            images=1,
        ) as attempt:
            attempt.mark_sent()
            generate_character_image(
                GEMINI_SEGMENT_PROMPT,
                dest,
                aspect_ratio="1:1",
                reference_path=ref,
                external_spend_guard=True,
            )
            attempt.observe(images=1, input_tokens=None)
        if not dest.is_file():
            raise MatteError("Gemini segmentation returned no image")
        with Image.open(dest) as painted:
            mask = painted.convert("RGB")
    return _apply_black_mask(source, mask)


def _apply_black_mask(source: Image.Image, mask: Image.Image) -> Image.Image:
    """Keep source RGB. Alpha comes from the Gemini plate: near-black is background."""
    import numpy as np  # noqa: PLC0415

    rgb = source.convert("RGB")
    if mask.size != rgb.size:
        mask = mask.resize(rgb.size, Image.Resampling.BILINEAR)
    luma = np.asarray(mask.convert("L"))
    alpha = np.where(luma > 12, 255, 0).astype(np.uint8)
    out = rgb.convert("RGBA")
    out.putalpha(Image.fromarray(alpha))
    return out


def _chroma_cut(image: Image.Image) -> Image.Image:
    from animation.parametric.factory.rigger import chroma_key_cutout  # noqa: PLC0415

    from .spend.guard import admit_unpriced  # noqa: PLC0415

    with admit_unpriced(provider="local", model="chroma_key_cutout", operation="cutout"):
        return chroma_key_cutout(image.convert("RGBA"))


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

    with billable(provider=provider, model=model, operation="matte", images=1) as attempt:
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
