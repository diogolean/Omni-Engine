"""Matte backends for Animind CORE.

``ANIMIND_MATTE_PROVIDER`` selects the backend:

- ``local`` (default): in-process / isolated rembg BiRefNet, same as before.
- ``fal``: ``POST https://fal.run/fal-ai/birefnet`` with ``FAL_KEY``.
- ``replicate``: Replicate ``men1scus/birefnet`` with ``REPLICATE_API_TOKEN``.
- ``chroma``: free key on the flat magenta backdrop every rig prompt asks for.
- ``auto``: the first hosted provider with a key and a published price, else
  ``chroma``. A hosted call that fails also falls back to ``chroma``. It never
  picks ``local``.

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
import time
from typing import Any

import numpy as np
from PIL import Image

from .spend.prices import lookup

_LOG = logging.getLogger("animind_core")
PROVIDERS = ("fal", "replicate", "local", "chroma", "auto")
# A bust on a clean key fills roughly half the frame. Outside this share the
# backdrop was not flat, or the key ate the character.
CHROMA_COVERAGE = (0.10, 0.92)
FAL_ENDPOINT = "https://fal.run/fal-ai/birefnet"
FAL_MODEL = "fal-ai/birefnet"
REPLICATE_PREDICTIONS = "https://api.replicate.com/v1/predictions"
REPLICATE_MODEL = "men1scus/birefnet"
# Pinned version from the official Replicate model page for men1scus/birefnet.
REPLICATE_VERSION = "f74986db0355b58403ed20963af156525e2891ea3c2d499bfbfb2a28cd87c5d7"
_HOSTED = {"fal": ("FAL_KEY", FAL_MODEL), "replicate": ("REPLICATE_API_TOKEN", REPLICATE_MODEL)}
_DEFAULT_TIMEOUT_S = 180.0
_POLL_S = 0.4


class MatteError(RuntimeError):
    """Hosted or local matte failed. The message names the missing setting or the provider fault."""


def provider_name() -> str:
    raw = (os.getenv("ANIMIND_MATTE_PROVIDER") or "local").strip().lower()
    if raw not in PROVIDERS:
        raise MatteError("ANIMIND_MATTE_PROVIDER must be fal, replicate, local, chroma, or auto")
    return raw


def describe() -> dict[str, Any]:
    """Requested and active backend for ``/v1/health``. Names settings, never values."""
    try:
        requested = provider_name()
    except MatteError as exc:
        return {"requested": "invalid", "active": None, "paid": False, "reason": str(exc)}
    if requested != "auto":
        missing = _missing(requested)
        return {
            "requested": requested, "active": None if missing else requested,
            "paid": requested in _HOSTED, "reason": f"{missing} is not set" if missing else None,
        }
    reasons = []
    for name, (_key, model) in _HOSTED.items():
        missing = _missing(name)
        if missing is None and lookup(name, model) is not None:
            return {"requested": "auto", "active": name, "paid": True, "reason": None}
        reasons.append(f"{missing} is not set" if missing else f"no published price for {model}")
    return {"requested": "auto", "active": "chroma", "paid": False, "reason": "; ".join(reasons)}


def _missing(provider: str) -> str | None:
    """Name of the unset secret a hosted provider needs."""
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
    name = provider_name()
    if name == "local":
        from .rig import BiRefNetMatte  # noqa: PLC0415

        return BiRefNetMatte()
    if name == "chroma":
        return ChromaMatte()
    if name == "auto":
        active = describe()["active"]
        return AutoMatte(active) if active in _HOSTED else ChromaMatte()
    return HostedMatte(name)


class ChromaMatte:
    """Local key on the flat backdrop. No model, no network, no cost."""

    def __init__(self) -> None:
        self.warnings: list[str] = []

    def __call__(self, image: Image.Image) -> Image.Image:
        from animation.parametric.factory.rigger import chroma_key_cutout  # noqa: PLC0415

        from .spend.guard import note_unbilled  # noqa: PLC0415

        note_unbilled(provider="local", model="chroma-key", operation="matte", reason="local")
        cut = chroma_key_cutout(image)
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
    """Hosted BiRefNet that keeps the character when the provider does not answer."""

    def __init__(self, provider: str) -> None:
        self.hosted = HostedMatte(provider)
        self.chroma: ChromaMatte | None = None
        self.reason = ""

    def __call__(self, image: Image.Image) -> Image.Image:
        from .spend.guard import SpendDenied  # noqa: PLC0415

        if self.chroma is None:
            try:
                return self.hosted(image)
            except (MatteError, SpendDenied) as exc:
                self.reason = f"{self.hosted.provider}: {exc}"
                _LOG.warning("hosted matte failed (%s); using the chroma key", self.reason)
                self.chroma = ChromaMatte()
        return self.chroma(image)

    def report(self) -> dict[str, Any]:
        if self.chroma is None:
            return self.hosted.report()
        return self.chroma.report() | {"fallbackFrom": self.reason}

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
