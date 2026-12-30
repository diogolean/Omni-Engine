"""Hosted BiRefNet adapters. HTTP is mocked; no paid provider is contacted."""
from __future__ import annotations

import base64
import io
from typing import Any

import httpx
import pytest
from PIL import Image, ImageDraw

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


def _clear_matte_keys(monkeypatch) -> None:
    for key in ("FAL_KEY", "REPLICATE_API_TOKEN", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(key, raising=False)


def test_default_provider_is_auto_and_skips_local_birefnet(monkeypatch):
    monkeypatch.delenv("ANIMIND_MATTE_PROVIDER", raising=False)
    _clear_matte_keys(monkeypatch)
    assert hosted_matte.configured_provider() == "auto"
    assert hosted_matte.resolve_provider() == "chroma"
    matte = hosted_matte.open_matte()
    try:
        assert isinstance(matte, hosted_matte.AutoMatte)
        assert not isinstance(matte, rig.BiRefNetMatte)
    finally:
        matte.close()


def test_auto_skips_hosted_cutout_without_keys(monkeypatch):
    monkeypatch.delenv("ANIMIND_MATTE_PROVIDER", raising=False)
    _clear_matte_keys(monkeypatch)
    monkeypatch.delenv("ANIMIND_GENERATION", raising=False)
    plate = Image.new("RGB", (64, 80), (255, 0, 255))
    for y in range(20, 60):
        for x in range(16, 48):
            plate.putpixel((x, y), (240, 200, 160))
    out = hosted_matte.open_matte()(plate)
    assert out.mode == "RGBA"
    assert out.getpixel((0, 0))[3] < 16
    assert out.getpixel((32, 40))[3] > 200


def test_explicit_local_still_opens_birefnet(monkeypatch):
    monkeypatch.setenv("ANIMIND_MATTE_PROVIDER", "local")
    matte = hosted_matte.open_matte()
    try:
        assert isinstance(matte, rig.BiRefNetMatte)
    finally:
        matte.close()


def test_unknown_provider_is_rejected(monkeypatch):
    monkeypatch.setenv("ANIMIND_MATTE_PROVIDER", "magic")
    with pytest.raises(hosted_matte.MatteError, match="auto, fal, replicate, gemini, chroma, or local"):
        hosted_matte.resolve_provider()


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


def test_gemini_segmentation_is_mocked_and_masks_black(monkeypatch, plate):
    monkeypatch.setenv("ANIMIND_MATTE_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.delenv("ANIMIND_GENERATION", raising=False)

    def fake_generate(prompt, destination, **_kwargs):
        mask = Image.new("RGB", plate.size, (0, 0, 0))
        mask.putpixel((4, 4), (240, 200, 160))
        mask.save(destination, format="PNG")
        return "gemini-2.5-flash-image"

    monkeypatch.setattr(
        "products.aiwake.animator.factory.create_puppet.generate_character_image",
        fake_generate,
    )
    out = hosted_matte.open_matte()(plate)
    assert out.mode == "RGBA"
    assert out.getpixel((0, 0))[3] == 0
    assert out.getpixel((4, 4))[3] == 255
    assert out.getpixel((4, 4))[:3] == (240, 200, 160)


def test_gemini_missing_key_names_the_env_var(monkeypatch):
    monkeypatch.setenv("ANIMIND_MATTE_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(hosted_matte.MatteError, match="GEMINI_API_KEY is not set"):
        hosted_matte.open_matte()


PRICED = """{"version": "t1", "entries": [{"provider": "fal", "model": "fal-ai/birefnet", "unit": "image",
 "microUsd": 5000, "source": "test", "sourceDate": "2026-12-30"}]}"""


@pytest.fixture()
def bust() -> Image.Image:
    image = Image.new("RGB", (200, 250), (255, 0, 255))
    ImageDraw.Draw(image).ellipse((50, 40, 150, 210), fill=(240, 200, 160))
    return image


@pytest.fixture()
def auto(monkeypatch):
    _clear_matte_keys(monkeypatch)
    for name in ("ANIMIND_PRICE_TABLE_JSON", "ANIMIND_GENERATION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANIMIND_MATTE_PROVIDER", "auto")


def test_auto_without_a_hosted_key_cuts_the_backdrop_for_free(auto, bust):
    assert hosted_matte.describe() == {
        "requested": "auto", "active": "chroma", "paid": False,
        "reason": "FAL_KEY is not set; REPLICATE_API_TOKEN is not set",
    }
    matte = hosted_matte.open_matte()
    cut = matte(bust)
    assert cut.getpixel((2, 2))[3] == 0
    assert cut.getpixel((100, 120)) == (240, 200, 160, 255)
    assert matte.report() == {"provider": "chroma", "warnings": []}


def test_auto_says_when_the_backdrop_was_not_flat(auto):
    noise = Image.effect_noise((200, 250), 120).convert("RGB")
    matte = hosted_matte.open_matte()
    matte(noise)
    assert matte.report()["warnings"]


def test_auto_needs_a_published_price_as_well_as_the_key(auto, monkeypatch):
    monkeypatch.setenv("FAL_KEY", "fal-test-key")
    assert hosted_matte.describe()["active"] == "chroma"
    assert "no published price for fal-ai/birefnet" in hosted_matte.describe()["reason"]
    monkeypatch.setenv("ANIMIND_PRICE_TABLE_JSON", PRICED)
    assert hosted_matte.describe() == {"requested": "auto", "active": "fal", "paid": True, "reason": None}


def test_auto_takes_fal_then_replicate(auto, monkeypatch):
    monkeypatch.setenv("ANIMIND_PRICE_TABLE_JSON", PRICED.replace("]}", """,
        {"provider": "replicate", "model": "men1scus/birefnet", "unit": "image", "microUsd": 5000,
         "source": "test", "sourceDate": "2026-12-30"}]}"""))
    monkeypatch.setenv("REPLICATE_API_TOKEN", "r8-test-token")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    assert hosted_matte.resolve_provider() == "replicate"
    monkeypatch.setenv("FAL_KEY", "fal-test-key")
    assert hosted_matte.resolve_provider() == "fal"


def _gemini(monkeypatch, answer) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def generate(_prompt, destination, **kwargs):
        calls.append(kwargs)
        answer(destination)

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.setattr("products.aiwake.animator.factory.create_puppet.generate_character_image", generate)
    return calls


def test_a_flat_backdrop_never_pays_gemini(auto, monkeypatch, bust):
    calls = _gemini(monkeypatch, lambda _path: pytest.fail("the free key was enough"))
    matte = hosted_matte.open_matte()
    matte(bust)
    assert calls == []
    assert matte.report()["provider"] == "chroma"


def test_gemini_rescues_a_backdrop_the_key_cannot_read(auto, monkeypatch):
    noise = Image.effect_noise((200, 250), 120).convert("RGB")

    def segment(path):
        mask = Image.new("RGB", (400, 500), (0, 0, 0))
        draw = ImageDraw.Draw(mask)
        draw.ellipse((100, 80, 300, 420), fill=(240, 200, 160))
        draw.ellipse((180, 200, 220, 240), fill=(0, 0, 0))  # a pupil
        mask.save(path, format="PNG")

    calls = _gemini(monkeypatch, segment)
    matte = hosted_matte.open_matte()
    cut = matte(noise)
    assert calls[0]["aspect_ratio"] == "4:5", "a square plate would be stretched over a 4:5 picture"
    assert cut.getpixel((2, 2))[3] == 0
    assert cut.getpixel((100, 110))[3] == 255, "dark ink inside the subject is not a hole"
    assert cut.getpixel((100, 160))[:3] == noise.getpixel((100, 160))
    assert matte.report() == {"provider": "gemini", "warnings": []}


def test_a_refused_spend_opens_no_socket_and_keeps_the_free_cut(auto, monkeypatch, bust):
    calls = _gemini(monkeypatch, lambda _path: pytest.fail("paid Gemini socket opened"))
    monkeypatch.setenv("FAL_KEY", "fal-test-key")
    monkeypatch.setenv("ANIMIND_PRICE_TABLE_JSON", PRICED)
    monkeypatch.setenv("ANIMIND_GENERATION", "1")
    monkeypatch.delenv("ANIMIND_SPEND_DATABASE_URL", raising=False)
    monkeypatch.setattr(httpx, "post", lambda *_a, **_k: pytest.fail("paid socket opened"))
    matte = hosted_matte.open_matte()
    assert matte(bust).getpixel((100, 120))[3] == 255
    matte(Image.effect_noise((200, 250), 120).convert("RGB"))
    assert calls == []
    assert [fault.split(":")[0] for fault in matte.report()["faults"]] == ["fal", "gemini"]
    assert matte.report()["warnings"], "an uneven backdrop is still reported"


def test_auto_keeps_the_character_when_the_provider_fails(auto, monkeypatch, bust):
    monkeypatch.setenv("FAL_KEY", "fal-test-key")
    monkeypatch.setenv("ANIMIND_PRICE_TABLE_JSON", PRICED)
    calls = []
    monkeypatch.setattr(httpx, "post", lambda *_a, **_k: calls.append(1) or _Response(status_code=500, payload={}))
    matte = hosted_matte.open_matte()
    assert matte(bust).getpixel((2, 2))[3] == 0
    matte(bust)
    assert len(calls) == 1, "a provider that failed is not asked again for this character"
    assert matte.report()["provider"] == "chroma"
    assert "HTTP 500" in matte.report()["faults"][0]


def test_health_names_a_missing_secret_without_failing(monkeypatch):
    monkeypatch.setenv("ANIMIND_MATTE_PROVIDER", "fal")
    monkeypatch.delenv("FAL_KEY", raising=False)
    assert hosted_matte.describe() == {
        "requested": "fal", "active": None, "paid": True, "reason": "FAL_KEY is not set",
    }
    monkeypatch.setenv("ANIMIND_MATTE_PROVIDER", "nope")
    assert hosted_matte.describe()["requested"] == "invalid"


def test_each_view_is_one_paid_cut_and_a_repeat_is_free(monkeypatch, tmp_path, bust, plate):
    from products.animind_core.spend import ledger
    from products.animind_core.spend.guard import frame_scope, open_frame
    from products.animind_core.tests.test_spend_guard import _limits

    _limits(monkeypatch, "public", ANIMIND_SPEND_LEDGER="sqlite")
    monkeypatch.delenv("ANIMIND_SPEND_DATABASE_URL")
    monkeypatch.setenv("ANIMIND_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FAL_KEY", "fal-test-key")
    monkeypatch.setenv("ANIMIND_PRICE_TABLE_JSON", PRICED)
    calls = []
    monkeypatch.setattr(
        httpx, "post", lambda *_a, **_k: calls.append(1) or _Response(payload={"image": {"url": _data_uri(_png())}}),
    )
    with frame_scope(open_frame(user_ref="u", role="user", request="req_views", origin="test")):
        matte = hosted_matte.HostedMatte("fal")
        for view in (bust, plate, bust):
            matte(view)
    assert len(calls) == 2
    assert ledger.holds()["global"]["settled"] == 2
