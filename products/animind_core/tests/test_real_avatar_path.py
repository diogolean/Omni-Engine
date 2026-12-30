"""``POST /v1/avatars`` through the paid branch. Google is replaced at the HTTP client seam."""
from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from products.animind_core import objects, render, rig
from products.animind_core.spend import ledger

KEY, ADMIN = "core-test-key", "admin-server-token"
OWN = {"Authorization": f"Bearer {KEY}", "X-Animind-User": "user_one"}
PAID = {**OWN, "X-Animind-Admin": ADMIN, "Idempotency-Key": "real-path-0001", "X-Request-Id": "real-request-0001"}
BODY = {"name": "Ada Lovelace", "prompt": "Ada Lovelace, cartoon bust", "generate": True}
BOXES = {"face": (170, 150, 470, 520), "left_eye": (237, 296, 293, 348),
         "right_eye": (347, 296, 403, 348), "mouth": (285, 425, 355, 455)}
SIZE = (640, 800)


def _bust(mouth: bool, number: int) -> bytes:
    """A flat bust on the magenta backdrop the prompts ask for. No two calls return the same picture."""
    image = Image.new("RGB", SIZE, (255, 0, 255))
    d = ImageDraw.Draw(image)
    d.rounded_rectangle((110, 520, 530, 880), 140, fill=(70 + number, 90, 140), outline=(25, 25, 35), width=6)
    d.ellipse((170, 150, 470, 520), fill=(240, 200, 160), outline=(25, 25, 35), width=6)
    for x in (265, 375):
        d.ellipse((x - 26, 298, x + 26, 346), fill=(250, 250, 248), outline=(25, 25, 35), width=3)
        d.ellipse((x - 14, 306, x + 14, 338), fill=(60, 40, 30))
        d.line((x - 26, 284, x + 26, 284), fill=(65, 42, 35), width=4)
    if mouth:
        d.line((285, 440, 355, 440), fill=(120, 40, 50), width=8)
    payload = io.BytesIO()
    image.save(payload, format="PNG")
    return payload.getvalue()


@pytest.fixture()
def google(monkeypatch):
    calls: list[str] = []

    def generate(_client, *, model, contents, kind, **_kwargs):
        calls.append(kind)
        if kind == "text":
            boxes = {
                name: [y0 * 1000 / SIZE[1], x0 * 1000 / SIZE[0], y1 * 1000 / SIZE[1], x1 * 1000 / SIZE[0]]
                for name, (x0, y0, x1, y1) in BOXES.items()
            }
            return SimpleNamespace(
                text=json.dumps(boxes),
                usage_metadata=SimpleNamespace(prompt_token_count=600, candidates_token_count=90),
            )
        prompt = contents if isinstance(contents, str) else contents[-1].text
        part = SimpleNamespace(inline_data=SimpleNamespace(data=_bust("remove the mouth" not in prompt, len(calls))))
        return SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))],
            usage_metadata=SimpleNamespace(prompt_token_count=1300),
        )

    monkeypatch.setattr("production.cost.google_guardrail.guarded_generate_content", generate)
    monkeypatch.setattr("production.cost.google_guardrail.make_guarded_gemini_client", lambda _key: object())
    return calls


@pytest.fixture()
def client(tmp_path, monkeypatch):
    for name in ("ANIMIND_FORCE_MOCK", "ANIMIND_DRY_RUN", "ANIMIND_SPEND_DATABASE_URL", "FAL_KEY",
                 "REPLICATE_API_TOKEN", "GOOGLE_API_KEY", "ANIMIND_AVATAR_MAX_IMAGES", "ANIMIND_PRICE_TABLE_JSON"):
        monkeypatch.delenv(name, raising=False)
    for name, value in {
        "CORE_API_KEY": KEY, "ANIMIND_ADMIN_TOKEN": ADMIN, "GEMINI_API_KEY": "not-a-real-key",
        "ANIMIND_DATA_DIR": str(tmp_path), "ANIMIND_PERSONAS_OFFLINE": "1", "ANIMIND_MATTE_PROVIDER": "auto",
        "ANIMIND_GENERATION": "1", "ANIMIND_AVATAR_SPEND_APPROVED": "1", "ANIMIND_SPEND_LEDGER": "sqlite",
        "ANIMIND_SPEND_BUDGET_CENTS": "300", "ANIMIND_SPEND_USER_CENTS": "200",
        "ANIMIND_SPEND_REQUEST_CENTS": "120", "ANIMIND_SPEND_TIMEOUT_MS": "60000",
        "ANIMIND_SPEND_MAX_RETRIES": "2", "ANIMIND_SPEND_RATE_PER_MIN": "60", "ANIMIND_SPEND_CONCURRENCY": "4",
        "ANIMIND_SPEND_MAX_INPUT_TOKENS": "8000", "ANIMIND_SPEND_MAX_OUTPUT_TOKENS": "4000",
        "ANIMIND_SPEND_MAX_TOTAL_TOKENS": "12000", "ANIMIND_SPEND_MAX_IMAGES": "18",
        "ANIMIND_SPEND_MAX_AUDIO_SEC": "180", "ANIMIND_SPEND_MAX_VIDEO_SEC": "180",
    }.items():
        monkeypatch.setenv(name, value)
    from products.animind_core.app import app

    return TestClient(app)


@pytest.mark.timeout(300)
def test_a_paid_avatar_is_cut_without_fal_and_its_cost_is_recorded(client, google):
    health = client.get("/v1/health").json()
    assert (health["mode"], health["avatarsReady"], health["ledger"]) == ("real", True, "sqlite")
    assert health["matte"]["active"] == "chroma"

    response = client.post("/v1/avatars", headers=PAID, json=BODY)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["generator"] == "gemini"
    assert body["provenance"]["realImage"] is True
    assert body["matte"] == {"provider": "chroma", "warnings": []}
    assert set(body["views"]) == {"front", "left", "right", "profile"}
    assert not [d for d in body["defects"] if "opaque" in d or "matte" in d]
    assert google.count("image") <= rig.MAX_IMAGE_CALLS

    images, texts = google.count("image"), google.count("text")
    per_image, per_text = 39_000 + 390, 180 + 225  # published rates on the mocked token counts
    assert body["usage"]["totals"]["estimatedMicro"] == images * per_image + texts * per_text
    held = ledger.holds()["global"]
    assert held == {"reserved": 0, "settled": images * 5 + texts * 2, "limit": 300}

    paid_calls = len(google)
    assert client.post("/v1/avatars", headers=PAID, json=BODY).json()["id"] == body["id"]
    assert len(google) == paid_calls
    skin = render.characters.find_skin(body["id"], body["owner"])
    assert skin is not None and (skin / "views" / "front" / "view.json").is_file()
    assert render.characters.find_skin(body["id"], "someone_else") is None


@pytest.mark.timeout(300)
def test_the_image_limit_stops_optional_views_not_the_character(client, google, monkeypatch):
    monkeypatch.setenv("ANIMIND_AVATAR_MAX_IMAGES", "4")
    monkeypatch.setenv("ANIMIND_SPEND_MAX_IMAGES", "4")
    body = client.post("/v1/avatars", headers=PAID, json=BODY).json()
    assert google.count("image") == 4
    assert {"front", "left"} <= set(body["views"])
    assert body["review_required"] is True
    assert "view_profile_missing" in body["defects"]


@pytest.mark.timeout(300)
def test_the_deadline_leaves_time_to_store_what_was_paid_for(client, google, monkeypatch):
    monkeypatch.setenv("ANIMIND_AVATAR_DEADLINE_S", "0.001")
    body = client.post("/v1/avatars", headers=PAID, json=BODY).json()
    assert body["generator"] == "gemini"
    assert google.count("image") < 4
    assert "view_front_missing" in body["defects"]


@pytest.mark.parametrize(("name", "value", "status", "detail"), [
    ("ANIMIND_SPEND_LEDGER", "", 503, "spend:ledger"),
    ("ANIMIND_AVATAR_SPEND_APPROVED", "", 403, "spend:approval"),
    ("GEMINI_API_KEY", "", 503, "spend:credential"),
    ("ANIMIND_SPEND_MAX_IMAGES", "4", 400, "spend:over_cap"),
])
def test_a_closed_gate_stops_before_google(client, google, monkeypatch, name, value, status, detail):
    monkeypatch.setenv(name, value)
    response = client.post("/v1/avatars", headers=PAID, json=BODY)
    assert (response.status_code, response.json()["detail"]) == (status, detail)
    assert google == []


def test_a_serverless_host_refuses_the_file_ledger(client, google, monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    response = client.post("/v1/avatars", headers=PAID, json=BODY)
    assert response.json()["detail"] == "spend:ledger"
    assert google == []
    assert objects.configured() is False
