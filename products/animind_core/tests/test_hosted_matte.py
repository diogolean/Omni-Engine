"""Hosted BiRefNet adapters. HTTP is mocked; no paid provider is contacted."""
from __future__ import annotations

import base64
import io
from typing import Any

import httpx
import pytest
from PIL import Image

from products.animind_core import assemble_body, hosted_matte, rig
from products.animind_core.spend.guard import SpendDenied


def _png(color: tuple[int, int, int, int] = (20, 180, 40, 255), size: tuple[int, int] = (8, 8)) -> bytes:
    payload = io.BytesIO()
    Image.new("RGBA", size, color).save(payload, format="PNG")
    return payload.getvalue()


def _data_uri(raw: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


class _Response:
    def __init__(self, status_code: int = 200, payload: Any = None, content: bytes = b"", text: str = ""):
        self.status_code = status_code
        self._payload = payload
        self.content = content
        self.text = text or ("" if payload is None else str(payload))

    def json(self) -> Any:
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


@pytest.fixture()
def plate() -> Image.Image:
    image = Image.new("RGB", (12, 10), (255, 0, 255))
    image.putpixel((4, 4), (240, 200, 160))
    return image


def test_default_provider_is_local(monkeypatch):
    monkeypatch.delenv("ANIMIND_MATTE_PROVIDER", raising=False)
    assert hosted_matte.provider_name() == "local"
    matte = hosted_matte.open_matte()
    try:
        assert isinstance(matte, rig.BiRefNetMatte)
    finally:
        matte.close()


def test_unknown_provider_is_rejected(monkeypatch):
    monkeypatch.setenv("ANIMIND_MATTE_PROVIDER", "chroma")
    with pytest.raises(hosted_matte.MatteError, match="fal, replicate, or local"):
        hosted_matte.provider_name()


def test_fal_missing_key_names_the_env_var(monkeypatch, plate):
    monkeypatch.setenv("ANIMIND_MATTE_PROVIDER", "fal")
    monkeypatch.delenv("FAL_KEY", raising=False)
    with pytest.raises(hosted_matte.MatteError, match="FAL_KEY is not set"):
        hosted_matte.open_matte()
    with pytest.raises(hosted_matte.MatteError, match="FAL_KEY is not set"):
        hosted_matte.HostedMatte("fal")


def test_replicate_missing_token_names_the_env_var(monkeypatch):
    monkeypatch.setenv("ANIMIND_MATTE_PROVIDER", "replicate")
    monkeypatch.delenv("REPLICATE_API_TOKEN", raising=False)
    with pytest.raises(hosted_matte.MatteError, match="REPLICATE_API_TOKEN is not set"):
        hosted_matte.open_matte()


def test_fal_cut_posts_birefnet_and_reads_the_png(monkeypatch, plate):
    monkeypatch.setenv("ANIMIND_MATTE_PROVIDER", "fal")
    monkeypatch.setenv("FAL_KEY", "fal-test-key")
    monkeypatch.delenv("ANIMIND_GENERATION", raising=False)
    seen: dict[str, Any] = {}
    cut = _png()

    def fake_post(url, headers=None, json=None, timeout=None):
        seen["url"] = url
        seen["headers"] = headers
        seen["json"] = json
        seen["timeout"] = timeout
        return _Response(payload={"image": {"url": _data_uri(cut)}})

    def forbidden_get(*_args, **_kwargs):
        raise AssertionError("fal data URI must not open a second download")

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(httpx, "get", forbidden_get)
    out = hosted_matte.open_matte()(plate)
    assert seen["url"] == hosted_matte.FAL_ENDPOINT
    assert seen["headers"]["Authorization"] == "Key fal-test-key"
    assert seen["json"]["image_url"].startswith("data:image/png;base64,")
    assert seen["json"]["sync_mode"] is True
    assert seen["timeout"] == hosted_matte.timeout_s()
    assert out.mode == "RGBA"
    assert out.getpixel((0, 0))[1] == 180
    assert "fal-test-key" not in str(seen["json"])


def test_fal_downloads_a_hosted_result_url(monkeypatch, plate):
    monkeypatch.setenv("FAL_KEY", "fal-test-key")
    monkeypatch.delenv("ANIMIND_GENERATION", raising=False)
    cut = _png((10, 20, 30, 128))

    monkeypatch.setattr(
        httpx, "post",
        lambda *_a, **_k: _Response(payload={"image": {"url": "https://cdn.example/cut.png"}}),
    )
    monkeypatch.setattr(httpx, "get", lambda url, headers=None, timeout=None: _Response(content=cut))
    out = hosted_matte.HostedMatte("fal")(plate)
    assert out.getpixel((0, 0))[:3] == (10, 20, 30)


def test_fal_http_error_is_reported(monkeypatch, plate):
    monkeypatch.setenv("FAL_KEY", "fal-test-key")
    monkeypatch.delenv("ANIMIND_GENERATION", raising=False)
    monkeypatch.setattr(httpx, "post", lambda *_a, **_k: _Response(status_code=503, payload={"detail": "busy"}))
    with pytest.raises(hosted_matte.MatteError, match="fal BiRefNet HTTP 503"):
        hosted_matte.HostedMatte("fal")(plate)


def test_fal_timeout_is_reported(monkeypatch, plate):
    monkeypatch.setenv("FAL_KEY", "fal-test-key")
    monkeypatch.setenv("ANIMIND_MATTE_TIMEOUT_S", "2")
    monkeypatch.delenv("ANIMIND_GENERATION", raising=False)

    def boom(*_a, **_k):
        raise httpx.TimeoutException("slow")

    monkeypatch.setattr(httpx, "post", boom)
    with pytest.raises(hosted_matte.MatteError, match="timed out after 2s"):
        hosted_matte.HostedMatte("fal")(plate)


def test_fal_missing_image_url_fails_closed(monkeypatch, plate):
    monkeypatch.setenv("FAL_KEY", "fal-test-key")
    monkeypatch.delenv("ANIMIND_GENERATION", raising=False)
    monkeypatch.setattr(httpx, "post", lambda *_a, **_k: _Response(payload={"image": {}}))
    with pytest.raises(hosted_matte.MatteError, match="no image url"):
        hosted_matte.HostedMatte("fal")(plate)


def test_replicate_cut_posts_pinned_birefnet(monkeypatch, plate):
    monkeypatch.setenv("ANIMIND_MATTE_PROVIDER", "replicate")
    monkeypatch.setenv("REPLICATE_API_TOKEN", "r8-test-token")
    monkeypatch.delenv("ANIMIND_GENERATION", raising=False)
    seen: dict[str, Any] = {}
    cut = _png((1, 2, 3, 255))

    def fake_post(url, headers=None, json=None, timeout=None):
        seen["url"] = url
        seen["headers"] = headers
        seen["json"] = json
        return _Response(payload={"status": "succeeded", "output": _data_uri(cut)})

    monkeypatch.setattr(httpx, "post", fake_post)
    out = hosted_matte.open_matte()(plate)
    assert seen["url"] == hosted_matte.REPLICATE_PREDICTIONS
    assert seen["headers"]["Authorization"] == "Bearer r8-test-token"
    assert seen["headers"]["Prefer"] == "wait"
    assert seen["json"]["version"] == hosted_matte.REPLICATE_VERSION
    assert seen["json"]["input"]["image"].startswith("data:image/png;base64,")
    assert out.getpixel((0, 0))[:3] == (1, 2, 3)


def test_replicate_polls_until_succeeded(monkeypatch, plate):
    monkeypatch.setenv("REPLICATE_API_TOKEN", "r8-test-token")
    monkeypatch.delenv("ANIMIND_GENERATION", raising=False)
    cut = _png((9, 8, 7, 255))
    polls = {"n": 0}

    monkeypatch.setattr(
        httpx, "post",
        lambda *_a, **_k: _Response(payload={
            "status": "processing",
            "urls": {"get": "https://api.replicate.com/v1/predictions/abc"},
        }),
    )

    def fake_get(url, headers=None, timeout=None):
        polls["n"] += 1
        if polls["n"] == 1:
            return _Response(payload={"status": "processing"})
        return _Response(payload={"status": "succeeded", "output": "https://cdn.example/out.png"})

    monkeypatch.setattr(hosted_matte.time, "sleep", lambda _s: None)
    downloads = {"n": 0}

    def fake_get_or_download(url, headers=None, timeout=None):
        if "predictions" in str(url):
            return fake_get(url, headers=headers, timeout=timeout)
        downloads["n"] += 1
        return _Response(content=cut)

    monkeypatch.setattr(httpx, "get", fake_get_or_download)
    out = hosted_matte.HostedMatte("replicate")(plate)
    assert polls["n"] >= 2
    assert downloads["n"] == 1
    assert out.getpixel((0, 0))[:3] == (9, 8, 7)


def test_replicate_failed_status_is_reported(monkeypatch, plate):
    monkeypatch.setenv("REPLICATE_API_TOKEN", "r8-test-token")
    monkeypatch.delenv("ANIMIND_GENERATION", raising=False)
    monkeypatch.setattr(
        httpx, "post",
        lambda *_a, **_k: _Response(payload={"status": "failed", "error": "nsfw"}),
    )
    with pytest.raises(hosted_matte.MatteError, match="Replicate BiRefNet failed"):
        hosted_matte.HostedMatte("replicate")(plate)


def test_generation_on_refuses_hosted_matte_before_the_socket(monkeypatch, plate):
    monkeypatch.setenv("FAL_KEY", "fal-test-key")
    monkeypatch.setenv("ANIMIND_GENERATION", "1")
    monkeypatch.delenv("ANIMIND_SPEND_DATABASE_URL", raising=False)

    def forbidden(*_a, **_k):
        raise AssertionError("paid socket opened")

    monkeypatch.setattr(httpx, "post", forbidden)
    monkeypatch.setattr(httpx, "get", forbidden)
    with pytest.raises(SpendDenied):
        hosted_matte.HostedMatte("fal")(plate)


def test_assemble_body_matte_plate_uses_the_selected_provider(monkeypatch, plate):
    monkeypatch.setenv("ANIMIND_MATTE_PROVIDER", "fal")
    monkeypatch.setenv("FAL_KEY", "fal-test-key")
    monkeypatch.delenv("ANIMIND_GENERATION", raising=False)
    cut = _png((40, 50, 60, 200))
    monkeypatch.setattr(
        httpx, "post",
        lambda *_a, **_k: _Response(payload={"image": {"url": _data_uri(cut)}}),
    )
    out = assemble_body.matte_plate(plate)
    assert out.mode == "RGBA"
    assert out.getpixel((0, 0))[3] == 200


def test_timeout_must_be_positive(monkeypatch):
    monkeypatch.setenv("ANIMIND_MATTE_TIMEOUT_S", "0")
    with pytest.raises(hosted_matte.MatteError, match="must be positive"):
        hosted_matte.timeout_s()
