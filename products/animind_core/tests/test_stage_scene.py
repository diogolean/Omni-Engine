"""Stage scenery stays a fixture unless every paid gate is open."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from products.animind_core import stage_scene

H = {"Authorization": "Bearer test-key"}
TOKEN = "stage-admin-token"


@pytest.fixture()
def closed(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("ANIMIND_SCENE_GEMINI", raising=False)
    monkeypatch.delenv("ANIMIND_GENERATION", raising=False)
    calls = {"paint": 0}

    def paint(theme_id, prompt, puppets_dir):  # noqa: ARG001
        calls["paint"] += 1
        raise AssertionError("painter")

    monkeypatch.setattr(stage_scene, "_paint", paint)
    return calls


def test_fixture_does_not_paint(closed):
    body = {"mode": "prompt", "prompt": "a library", "characterNames": ["Albert Einstein", "Einstein charge"]}
    painted = stage_scene.resolve(body, admin=True)
    assert painted["source"] == "fixture"
    assert painted["preview"] is True
    assert painted["live"] is False
    assert painted["imageUrl"] is None
    assert painted["scenario"] == "studio"
    assert closed["paint"] == 0


def test_flag_and_key_still_wait_for_the_ledger(monkeypatch, closed):
    monkeypatch.setenv("ANIMIND_SCENE_GEMINI", "1")
    monkeypatch.setenv("ANIMIND_GENERATION", "1")
    monkeypatch.setenv("GEMINI_API_KEY", "present-but-not-used")
    assert stage_scene.gemini_ready() is True
    painted = stage_scene.resolve(
        {"prompt": "observatory", "characterNames": ["Albert Einstein"]},
        admin=True,
    )
    assert painted["preview"] is True
    assert closed["paint"] == 0
    assert stage_scene.resolve({"prompt": "observatory", "characterNames": ["Ada"]}, admin=False)["preview"] is True
    assert closed["paint"] == 0


def test_open_frame_reuses_the_aiwake_painter(monkeypatch, tmp_path):
    monkeypatch.setenv("ANIMIND_SCENE_GEMINI", "1")
    monkeypatch.setenv("ANIMIND_GENERATION", "1")
    monkeypatch.setenv("GEMINI_API_KEY", "present-but-not-used")
    monkeypatch.setenv("ANIMIND_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(stage_scene, "ledger_open", lambda: True)
    seen = {}

    def paint(theme_id, prompt, puppets_dir):
        seen["theme_id"] = theme_id
        seen["prompt"] = prompt
        seen["dir"] = puppets_dir
        destination = puppets_dir / "shared_backgrounds" / f"{theme_id}.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"\x89PNG\r\n\x1a\n")
        return {"path": str(destination), "theme_id": theme_id}

    monkeypatch.setattr(stage_scene, "_paint", paint)
    body = {"prompt": "A chamber of philosophers", "characterNames": ["Albert Einstein"]}
    painted = stage_scene.generate(body, base_url="http://core.test")
    assert seen["prompt"] == "A chamber of philosophers"
    assert seen["theme_id"].startswith("stage_")
    assert seen["theme_id"] not in stage_scene._BENCHMARKS
    assert painted["preview"] is False
    assert painted["source"] == "core"
    assert painted["live"] is False
    assert painted["imageUrl"].startswith("http://core.test/v1/files/stage/shared_backgrounds/stage_")
    assert painted["imageUrl"].endswith(".png")


def test_route_is_a_fixture_without_admin(monkeypatch, tmp_path):
    monkeypatch.setenv("CORE_API_KEY", "test-key")
    monkeypatch.setenv("ANIMIND_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ANIMIND_ADMIN_TOKEN", TOKEN)
    monkeypatch.setenv("ANIMIND_SCENE_GEMINI", "1")
    monkeypatch.setenv("ANIMIND_GENERATION", "1")
    monkeypatch.setenv("GEMINI_API_KEY", "present-but-not-used")
    calls = {"paint": 0}

    def paint(*_args, **_kwargs):
        calls["paint"] += 1
        raise AssertionError("painter")

    monkeypatch.setattr(stage_scene, "_paint", paint)
    from products.animind_core.app import app

    client = TestClient(app)
    body = {"prompt": "debate hall", "characterNames": ["Albert Einstein", "Einstein charge"]}
    missing = client.post("/v1/stage/scenery", headers=H, json=body)
    assert missing.status_code == 200, missing.text
    assert missing.json()["preview"] is True
    assert missing.json()["source"] == "fixture"
    assert "gemini" not in missing.text.lower()
    admin = client.post("/v1/stage/scenery", headers={**H, "X-Animind-Admin": TOKEN}, json=body)
    assert admin.status_code == 200, admin.text
    assert admin.json()["preview"] is True
    assert calls["paint"] == 0
    assert client.post("/v1/stage/scenery", json=body).status_code == 401
