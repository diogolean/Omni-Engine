"""Approved Einstein and Newton: served as filed, under their own id. The refused plate never comes back."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from fastapi import HTTPException

from products.animind_core import characters, generate_avatar, objects, push_puppets, rig
from products.animind_core.tests.test_einstein_product import _offline, _refuse_image, make_plate

BASE = "http://test"
OWNER = "a" * 24
NAMES = {rig.EINSTEIN_PLATE_ID: "Albert Einstein", rig.NEWTON_PLATE_ID: "Isaac Newton"}


@pytest.fixture(scope="module")
def cut(tmp_path_factory) -> Path:
    return make_plate(tmp_path_factory.mktemp("cut") / "cut")


def _pack(cut: Path, root: Path, key: str, name: str) -> Path:
    skin = root / key
    shutil.copytree(cut, skin)
    (skin / "character.json").write_text(json.dumps({
        "id": key, "name": name, "status": "ready", "type": "rig", "artStyle": "cartoon",
        "generator": "gemini", "imageUrl": "character.png", "createdAt": "2026-11-02T19:44:10+00:00",
        "viewStatus": {"left": "image-model", "right": "mirror of left", "front": "ready"},
        "qa": {"score": 100, "costUsd": 0.0, "failed": []},
    }), encoding="utf-8")
    return skin


def _hashes(skin: Path) -> dict[str, str]:
    return {
        path.relative_to(skin).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in skin.rglob("*") if path.is_file()
    }


def _ask(name: str, **extra) -> dict:
    return characters.create_character(
        {"name": name, "source": {"kind": "prompt", "prompt": name}, "artStyle": "cartoon", **extra}, BASE,
    )


@pytest.fixture()
def packs(cut, tmp_path, monkeypatch) -> Path:
    _offline(monkeypatch, tmp_path)
    _refuse_image(monkeypatch)

    def refuse(*_args, **_kwargs):
        raise AssertionError("a validated pack must not be built again")

    monkeypatch.setattr(rig, "build_einstein_product", refuse)
    monkeypatch.setattr(rig, "build_rig", refuse)
    root = characters.puppets_dir()
    for key, name in NAMES.items():
        _pack(cut, root, key, name)
        # Newer packs of the same person must not win.
        extra = _pack(cut, root, f"{key}_profile", name)
        record = json.loads((extra / "character.json").read_text(encoding="utf-8"))
        record["createdAt"] = "2026-12-30T00:00:00+00:00"
        (extra / "character.json").write_text(json.dumps(record), encoding="utf-8")
    return root


@pytest.mark.parametrize("key", NAMES)
@pytest.mark.parametrize("extra", [{}, {"reuse": False}, {"rawPrompt": "a new drawing"}])
def test_a_request_returns_the_validated_id_untouched(packs, key, extra):
    before = _hashes(packs / key)
    found = _ask(NAMES[key], **extra)
    assert found["id"] == key and found["status"] == "ready" and found["reused"] is True
    after = _hashes(packs / key)
    assert {name: after[name] for name in before} == before
    assert sorted(path.name for path in packs.iterdir()) == sorted([*NAMES, *(f"{k}_profile" for k in NAMES)])
    prefix = f"{BASE}/v1/files/puppets/{key}/"
    assert found["imageUrl"] == f"{prefix}character.png"
    for view in ("front", "left", "right"):
        assert all(layer["url"].startswith(f"{prefix}views/{view}/") for layer in found["views"][view]["layers"])
    assert characters.reusable(NAMES[key], "cartoon", BASE)["id"] == key


def test_an_owned_avatar_keeps_the_shared_art(packs):
    before = _hashes(packs / rig.EINSTEIN_PLATE_ID)
    result = generate_avatar.generate_avatar({"name": "Isaac Newton", "generate": True}, OWNER, BASE)
    assert result["id"] == rig.NEWTON_PLATE_ID
    result = generate_avatar.generate_avatar({"name": "Albert Einstein", "generate": True}, OWNER, BASE)
    assert result["id"] == rig.EINSTEIN_PLATE_ID
    assert not {"view_profile_missing", "view_right_reused_mirror"} & set(result["defects"])
    assert generate_avatar.keep(OWNER, result) == generate_avatar.get(OWNER, rig.EINSTEIN_PLATE_ID)
    # The owner has only the record. The render still reads the shared layers.
    assert characters.find_skin(rig.EINSTEIN_PLATE_ID, OWNER) == packs / rig.EINSTEIN_PLATE_ID
    after = _hashes(packs / rig.EINSTEIN_PLATE_ID)
    assert {name: after[name] for name in before} == before


def test_the_refused_plate_maps_to_the_validated_one(packs, cut):
    refused = _pack(cut, packs, rig.REJECTED_EINSTEIN_ID, "Albert Einstein")
    assert characters.find_skin(rig.REJECTED_EINSTEIN_ID) == packs / rig.EINSTEIN_PLATE_ID
    assert characters.find_skin(rig.REJECTED_EINSTEIN_ID, OWNER) == packs / rig.EINSTEIN_PLATE_ID
    shutil.rmtree(packs / rig.EINSTEIN_PLATE_ID)
    assert characters.find_skin(rig.REJECTED_EINSTEIN_ID) == refused


def test_the_refused_plate_is_never_a_source(cut, tmp_path, monkeypatch):
    _offline(monkeypatch, tmp_path)
    _refuse_image(monkeypatch)
    root = characters.puppets_dir()
    refused = _pack(cut, root, rig.REJECTED_EINSTEIN_ID, "Albert Einstein")
    disguised = shutil.copytree(refused, root / rig.EINSTEIN_PLATE_ID)
    for source in (refused, disguised):
        with pytest.raises(rig.EinsteinPlateMissing):
            rig.build_einstein_product(tmp_path / "skin", str, cached=source, searched=[])
    assert rig.locate_einstein_plate()[0] is None
    with pytest.raises(rig.EinsteinPlateMissing):
        _ask("Albert Einstein")
    assert not (tmp_path / "skin").exists()


@pytest.mark.parametrize("redraw", [characters.rerig, characters.regenerate_front])
def test_approved_art_is_not_redrawn(packs, redraw):
    with pytest.raises(HTTPException) as caught:
        redraw(rig.EINSTEIN_PLATE_ID, BASE)
    assert caught.value.status_code == 409


def test_who_gets_a_validated_pack():
    assert rig.validated_id("Sir Isaac Newton") == rig.NEWTON_PLATE_ID
    assert rig.validated_id("newton") == rig.NEWTON_PLATE_ID
    assert rig.validated_id("Isaac Newton", "he inspired Einstein") == rig.NEWTON_PLATE_ID
    assert rig.validated_id("einstein") == rig.EINSTEIN_PLATE_ID
    assert rig.validated_id("Newton, Massachusetts", "a teacher") is None
    assert rig.validated_id("Albert Camus") is None


def test_a_pushed_pack_serves_an_empty_instance(cut, tmp_path, monkeypatch):
    _offline(monkeypatch, tmp_path / "data")
    _refuse_image(monkeypatch)
    stored: dict[str, bytes] = {}

    class Store:
        def put(self, name, body, _content_type):
            stored[name] = body

        def get(self, name):
            return stored.get(name)

    monkeypatch.setattr(objects, "store", Store)
    source = tmp_path / "packs"
    pack = _pack(cut, source, rig.NEWTON_PLATE_ID, "Isaac Newton")
    (pack / "prev31").mkdir()
    (pack / "prev31" / "old.png").write_bytes(b"old")
    before = _hashes(pack)
    push_puppets.push(source, BASE, [rig.NEWTON_PLATE_ID], check=True)
    assert stored == {}
    monkeypatch.setattr(objects, "configured", lambda: True)
    push_puppets.push(source, BASE, [rig.NEWTON_PLATE_ID])
    assert _hashes(pack) == before
    assert list(stored) == [f"animind-core/assets/puppets/{rig.NEWTON_PLATE_ID}.tar"]
    found = _ask("Isaac Newton")
    skin = characters.puppets_dir() / rig.NEWTON_PLATE_ID
    assert found["id"] == rig.NEWTON_PLATE_ID and not (skin / "prev31").exists()
    assert characters.load(rig.NEWTON_PLATE_ID)["imageUrl"] == found["imageUrl"]

    _pack(cut, source, rig.REJECTED_EINSTEIN_ID, "Albert Einstein")
    with pytest.raises(ValueError):
        push_puppets.push(source, BASE, [rig.NEWTON_PLATE_ID, rig.REJECTED_EINSTEIN_ID])
