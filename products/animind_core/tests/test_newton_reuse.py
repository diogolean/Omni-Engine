"""Local archive -> owner library -> dry-run debate. All artwork is tiny synthetic squares."""
from __future__ import annotations

import json
import os
import secrets
import shutil
import socket
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from products.animind_core import casting, characters, debate, objects, owner, personas, rig
from products.animind_core.spend import guard, ledger

FIXTURES = Path(__file__).parent / "fixtures" / "newton"
OWNER = owner.accept_user("reader")
NEWTON = "isaac_newton"


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith("ANIMIND_SPEND_") or key in {"ANIMIND_PERSONAS_OFFLINE", "ANIMIND_FORCE_MOCK"}:
            monkeypatch.delenv(key)
    monkeypatch.setenv("ANIMIND_DATA_DIR", str(tmp_path / "library"))
    monkeypatch.setattr(debate, "_DEBATES", {})

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected network, generation, provider or spend call")

    for module, attr in (
        (socket.socket, "connect"), (objects, "push_file"), (objects, "push_character"),
        (personas, "build"), (casting, "wikidata"), (characters, "create_character"),
        (rig, "build_rig"), (debate.FixtureProvider, "_dispatch"),
        (guard, "open_frame"), (ledger, "configured"), (ledger, "reserve"), (ledger, "connect"),
    ):
        monkeypatch.setattr(module, attr, forbidden)


@pytest.fixture()
def archive(tmp_path):
    data = shutil.copytree(FIXTURES, tmp_path / "animind-data-p26")
    for skin in (data / "assets" / "puppets").iterdir():
        tile = Image.new("RGBA", (2, 2), (50, 70, 90, 180))
        for name in ("body", "head", "eyes_open", "eyes_half", "eyes_blink", "character"):
            tile.save(skin / f"{name}.png")
        (skin / "mouths").mkdir()
        for code in (*rig.VISEMES, "O", "smug_smile", "stressed_grimace"):
            tile.save(skin / "mouths" / f"mouth_{code}.png")
        for view in ("front", "left", "right"):
            part = (tile, (2, 3))
            parts = {
                "size": (8, 12), "head": part, "torso": part, "neck": part, "brows": part,
                "eyes": part, "eyes_closed": part, "eyes_half": part,
                "visemes": dict.fromkeys(rig.VISEMES, part),
            }
            rig._write_view(parts, skin / "views" / view, str, mirror=view == "right")
    return data / "assets" / "puppets"


@pytest.fixture()
def client(monkeypatch):
    key = secrets.token_hex(16)
    monkeypatch.setenv("CORE_API_KEY", key)
    from products.animind_core.app import app

    return TestClient(app, headers={"X-API-Key": key, "X-Animind-User": "reader"})


def test_import_reuses_the_complete_cut_and_private_persona(archive, client):
    source = archive / NEWTON
    (source / "character.json").write_text('{"owner": "old", "id": "old"}')
    front = source / "views/front/view.json"
    doc = json.loads(front.read_text())
    doc["visemes"]["A"]["url"] = "https://old.invalid/views/front/mouths/A.png"
    front.write_text(json.dumps(doc))
    result = characters.import_puppet(source, OWNER)
    assert result == characters.import_puppet(source, OWNER)
    assert result["id"] == NEWTON and result["name"] == "Isaac Newton"
    assert result["status"] == "ready" and result["ready"] and result["reused"]
    assert result["providerCalls"] == 0 and result["qa"]["costUsd"] is None
    assert set(result["views"]) == {"front", "left", "right"}
    assert client.get(f"/v1/avatars/{NEWTON}").json() == result
    assert client.get(f"/v1/avatars/{NEWTON}", headers={"X-Animind-User": "other"}).status_code == 404
    skin = characters.find_skin(NEWTON, OWNER)
    assert skin and skin != source and characters.find_skin(NEWTON) is None
    assert "old.invalid" in front.read_text()
    for original in source.rglob("*.png"):
        assert (skin / original.relative_to(source)).read_bytes() == original.read_bytes()
    layer = result["views"]["front"]["visemes"]["A"]
    assert client.get(layer["url"]).content == (source / "views/front/mouths/A.png").read_bytes()
    assert client.get(layer["url"], headers={"X-Animind-User": "other"}).status_code == 404
    assert Path(rig.load_view(skin, "front")["visemes"]["A"]["url"]) == skin / "views/front/mouths/A.png"
    with personas.user_scope(OWNER):
        sheet = personas.load(NEWTON, "en-US")
    assert sheet["name"] == result["name"] and sheet["language"] == result["language"] == "en-US"
    assert sheet["persona"] == "Explains motion through forces and tests predictions against observations."
    assert personas.load(NEWTON, "en-US", fetch=False)["found"] is False


@pytest.mark.parametrize("missing", ["puppet.json", "views/right/mouths/X.png", "views/left/eyes.png",
                                     "views/front/torso.png", "views/front/view.json"])
def test_incomplete_import_leaves_no_ready_record_or_persona(archive, missing):
    (archive / NEWTON / missing).unlink()
    with pytest.raises(ValueError):
        characters.import_puppet(archive / NEWTON, OWNER)
    assert characters.local_characters(OWNER) == []
    assert not personas.cache_path(NEWTON, "en-US", OWNER).exists()


def test_einstein_vs_newton_dry_run(archive, client, monkeypatch):
    characters.import_puppet(archive / NEWTON, OWNER)
    characters.import_puppet(archive / rig.EINSTEIN_PLATE_ID, OWNER)
    shutil.rmtree(archive.parents[1])
    monkeypatch.setattr(objects, "restore", lambda *_: pytest.fail("dry run tried remote storage"))
    body = {"prompt": "Einstein vs Newton", "theme": "gravity", "dryRun": True}
    response = client.post("/v1/debates", json=body)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["dryRun"] is True and result["providerCalls"] == 0
    assert result["qa"]["costUsd"] is None and result["usage"]["calls"] == []
    assert result["usage"]["totals"]["reportedMicro"] is None
    assert result["writer"] == "fixture" and result["llm"]["live"] is False
    assert result["characters"] == [
        {"id": rig.EINSTEIN_PLATE_ID, "name": "Albert Einstein"},
        {"id": NEWTON, "name": "Isaac Newton"},
    ]
    assert result["personas"] == ["Albert Einstein", "Isaac Newton"]
    assert [(line["speaker"], line["name"], line["text"]) for line in result["lines"]] == [
        (0, "Albert Einstein", "Synthetic Einstein fixture about gravity."),
        (1, "Isaac Newton", "Synthetic Newton fixture about gravity."),
    ]
    assert client.get(f"/v1/debates/{result['id']}").json() == result
    assert client.post("/v1/debates", json=body, headers={"X-Animind-User": "other"}).status_code == 404
    assert client.get(f"/v1/debates/{result['id']}", headers={"X-Animind-User": "other"}).status_code == 404
    assert "users/" not in response.text
    minimal = client.post("/v1/debates", json={"prompt": "Einstein vs Newton", "dryRun": True})
    assert minimal.json()["characters"] == result["characters"]


def test_explicit_ids_and_missing_or_duplicate_cast(archive, client):
    characters.import_puppet(archive / NEWTON, OWNER)
    request = {"personas": [NEWTON, rig.EINSTEIN_PLATE_ID], "theme": "time", "language": "en", "dryRun": True}
    assert client.post("/v1/debates", json=request).status_code == 404
    (archive.parents[1] / "personas/en-US/albert_einstein.yaml").unlink()
    characters.import_puppet(archive / rig.EINSTEIN_PLATE_ID, OWNER, name="Albert Einstein")
    result = client.post("/v1/debates", json=request).json()
    assert result["personas"] == ["Isaac Newton", "Albert Einstein"]
    assert all(line["kind"] == "fixture" and line["text"] is None for line in result["lines"])
    duplicate = {**request, "personas": ["Newton", NEWTON]}
    assert client.post("/v1/debates", json=duplicate).status_code == 400


def test_ambiguous_surname_needs_an_explicit_choice(archive, client):
    characters.import_puppet(archive / NEWTON, OWNER)
    characters.import_puppet(archive / rig.EINSTEIN_PLATE_ID, OWNER)
    second = shutil.copytree(archive / NEWTON, archive / "another_newton")
    characters.import_puppet(second, OWNER)
    body = {"prompt": "Einstein vs Newton", "dryRun": True}
    assert client.post("/v1/debates", json=body).status_code == 404
    full = client.post("/v1/debates", json={**body, "prompt": "Einstein vs Isaac Newton"})
    assert full.json()["characters"][1]["id"] == NEWTON
