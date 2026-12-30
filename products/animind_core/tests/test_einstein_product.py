"""Einstein on the product path: a complete cached plate, or an error. Never a drawn bust."""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException
from PIL import Image

from products.animind_core import (
    approval,
    avatar,
    brow_draw,
    characters,
    mouth_anchor,
    mouthset,
    objects,
    qa,
    render,
    rig,
    settings,
)

_PAID = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "TOGETHER_API_KEY",
    "OPENROUTER_API_KEY",
    "ANIMIND_IMAGE_MODEL",
)


def _offline(monkeypatch, data: Path) -> None:
    monkeypatch.setenv("ANIMIND_DATA_DIR", str(data))
    monkeypatch.delenv("ANIMIND_FORCE_MOCK", raising=False)
    for key in _PAID:
        monkeypatch.delenv(key, raising=False)
    # The product search also looks in ~/.animind-core. Tests must not pick up
    # a plate installed on the machine that happens to run them.
    home = data / "home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Path, "home", lambda: home)


def _refuse_image(monkeypatch) -> None:
    def refuse(*_args, **_kwargs):
        raise AssertionError("the Einstein product path must not call the image model")

    monkeypatch.setattr(
        "products.aiwake.animator.factory.create_puppet.generate_character_image",
        refuse,
    )
    monkeypatch.setattr(
        "products.aiwake.animator.factory.create_puppet.create_puppet",
        refuse,
    )


def make_plate(folder: Path) -> Path:
    """A complete synthetic cut, standing in for the private photographed plate."""
    approval.build_einstein(folder)
    shutil.copy2(folder / "character.png", folder / "source_front.png")
    mouthset.repair_filled_rests(folder)
    mouth_anchor.clear_painted_smiles(folder)
    brow_draw.repair_orientation(folder)
    qa.finalize(folder, 0.0, {})
    return folder


def _install_plate(data: Path) -> Path:
    return make_plate(data / "assets" / "puppets" / rig.EINSTEIN_PLATE_ID)


def _einstein(base: str = "http://test") -> dict:
    return characters.create_character(
        {
            "name": "Albert Einstein",
            "source": {"kind": "prompt", "prompt": "Albert Einstein"},
            "artStyle": "cartoon",
        },
        base,
    )


def _assert_names_the_plate_and_paths(error: HTTPException, data: Path) -> None:
    assert error.status_code == 503
    assert error.detail.startswith("einstein_plate_missing:")
    assert str(data / "assets" / "puppets" / rig.EINSTEIN_PLATE_ID) in error.detail


def test_without_the_plate_build_rig_fails_and_draws_nothing(tmp_path, monkeypatch):
    _offline(monkeypatch, tmp_path)
    _refuse_image(monkeypatch)
    skin = tmp_path / "skin"
    with pytest.raises(rig.EinsteinPlateMissing) as caught:
        rig.build_rig("Albert Einstein", skin, lambda path: path.name)
    _assert_names_the_plate_and_paths(caught.value, tmp_path)
    assert not skin.exists()


def test_without_the_plate_no_character_is_saved(tmp_path, monkeypatch):
    _offline(monkeypatch, tmp_path)
    _refuse_image(monkeypatch)
    with pytest.raises(rig.EinsteinPlateMissing) as caught:
        _einstein()
    _assert_names_the_plate_and_paths(caught.value, tmp_path)
    assert list(characters.puppets_dir().glob("*/character.json")) == []


def test_an_incomplete_plate_is_refused(tmp_path, monkeypatch):
    _offline(monkeypatch, tmp_path)
    plate = _install_plate(tmp_path)
    (plate / "views" / "left" / "view.json").unlink()
    with pytest.raises(rig.EinsteinPlateMissing):
        _einstein()


def test_a_drawn_rig_is_never_a_ready_character(tmp_path, monkeypatch):
    _offline(monkeypatch, tmp_path)
    monkeypatch.setattr(rig, "build_einstein_product", lambda *_a, **_k: {"generator": "procedural", "plateSearch": []})
    with pytest.raises(rig.EinsteinPlateMissing):
        _einstein()
    assert list(characters.puppets_dir().glob("*/character.json")) == []


def test_an_empty_instance_restores_the_plate_from_blob(tmp_path, monkeypatch):
    """The shipped archive is enough: a new serverless disk has no plate folder."""
    _offline(monkeypatch, tmp_path)
    stored: dict[str, bytes] = {}

    class Store:
        def put(self, name, body, _content_type):
            stored[name] = body

        def get(self, name):
            return stored.get(name)

    monkeypatch.setattr(objects, "configured", lambda: True)
    monkeypatch.setattr(objects, "store", Store)
    plate = _install_plate(tmp_path)
    (plate / "character.json").write_text(json.dumps({"id": rig.EINSTEIN_PLATE_ID}), encoding="utf-8")
    objects.push_character(plate)
    assert list(stored) == [f"animind-core/assets/puppets/{rig.EINSTEIN_PLATE_ID}.tar"]
    shutil.rmtree(plate)
    found, _report = rig.locate_einstein_plate()
    assert found == plate


def test_product_character_renders_the_plate(tmp_path, monkeypatch):
    """POST /v1/characters copies the plate, and the render loader reads it."""
    _offline(monkeypatch, tmp_path)
    _install_plate(tmp_path)
    _refuse_image(monkeypatch)
    built = _einstein()
    assert built["generator"] == "cached-plate"
    assert built["status"] == "ready"
    assert "arte mock" not in (built.get("generatorNote") or "")
    assert rig.EINSTEIN_PLATE_ID in (built.get("generatorNote") or "")
    assert built["qa"]["score"] == 100
    assert built["qa"]["costUsd"] == 0.0
    for key in ("mouthAnchor", "landmarks", "mouthOpen", "skin"):
        assert key not in (built["qa"]["failed"] or [])
    skin = characters.puppets_dir() / built["id"]
    head = next(layer for layer in rig.load_view(skin, "front")["layers"] if layer["name"] == "head")
    plate = np.asarray(Image.open(head["url"]).convert("RGB"))
    assert float(plate.std()) > 18
    loaded = render._rig_views(characters.find_skin(built["id"]), "solo", 0)
    assert loaded is not None and set(loaded) == {"front", "left", "right"}
    scene, _track = approval.monologue(skin, name="Albert Einstein")
    assert (scene.OW, scene.OH) == (1280, 720)
    assert scene.duration_s >= 10.0
    cues = {cue["v"] for line in scene.script for cue in line["visemes"]}
    assert "X" in cues and len(cues) >= 3
    front = json.loads((skin / "views" / "front" / "view.json").read_text(encoding="utf-8"))
    anchor = front["mouthQA"]["anchor"]
    face = front["mouthQA"]["face"]
    width = max(1, int(face[2]) - int(face[0]))
    centre = (int(face[0]) + int(face[2])) / 2
    assert anchor["view"] == "front"
    assert abs((anchor["x"] - centre) / width) <= 0.01


def test_rerig_of_the_product_bust_does_not_create_puppet(tmp_path, monkeypatch):
    _offline(monkeypatch, tmp_path)
    _refuse_image(monkeypatch)
    _install_plate(tmp_path)
    built = _einstein()
    skin = characters.puppets_dir() / built["id"]
    again = avatar.rerig_from_plate(
        skin,
        description="Albert Einstein",
        url=lambda path: path.name,
        character_id=built["id"],
        name="Albert Einstein",
        edit=False,
    )
    assert again["qa"]["costUsd"] == 0.0
    assert again["frontShot"] == "facing_front"


def test_rerig_no_edit_survives_a_viseme_canvas_mismatch(tmp_path, monkeypatch):
    """``--no-edit`` finalizes the saved cut. It does not call create_puppet or the scale reject."""
    _offline(monkeypatch, tmp_path)
    _refuse_image(monkeypatch)
    _install_plate(tmp_path)
    built = _einstein()
    skin = characters.puppets_dir() / built["id"]
    # The product copy of the photographed plate, not the procedural bust.
    document = json.loads((skin / "character.json").read_text(encoding="utf-8"))
    document["model"] = rig.EINSTEIN_PLATE_ID
    document["generator"] = "cached-plate"
    (skin / "character.json").write_text(json.dumps(document), encoding="utf-8")
    for view_name in ("left", "front"):
        spec = skin / "views" / view_name / "view.json"
        doc = json.loads(spec.read_text(encoding="utf-8"))
        doc.setdefault("mouthQA", {})["mouths"] = "human"
        doc["visemes"]["A"]["w"] = int(doc["visemes"]["X"]["w"]) + 36
        spec.write_text(json.dumps(doc), encoding="utf-8")
    again = avatar.rerig_from_plate(
        skin,
        description="Albert Einstein",
        url=lambda path: path.name,
        character_id=built["id"],
        name="Albert Einstein",
        edit=False,
    )
    assert again["qa"]["costUsd"] == 0.0
    assert again["frontShot"] == "facing_front"
    assert again["qa"]["score"] >= 90
    failed = again["qa"]["failed"]
    assert failed == [] or not any(key in failed for key in qa.APPROVAL)
    gates = again["qa"]["gates"]
    for key in ("front", "doubleMouth", "brow_arch", "mouthAnchor", "mouthOpen", "skin", "landmarks"):
        assert gates[key]["pass"], (key, gates[key])
    assert gates["brow_arch"]["value"] != "inverse"
    stored = json.loads((skin / "character.json").read_text(encoding="utf-8"))
    assert stored["status"] == "ready"


def test_an_older_three_quarter_plate_is_reused_without_create_puppet(tmp_path, monkeypatch):
    """A complete cut is copied when the plate file is newer than the views.

    This plate's boxes already pass the front gate, so a left anchor tag is
    copied as filed. A front that fails symmetry is warped from the left view.
    """
    _offline(monkeypatch, tmp_path)
    _refuse_image(monkeypatch)
    plate = tmp_path / "assets" / "puppets" / rig.EINSTEIN_PLATE_ID
    make_plate(plate)
    plate_file = rig._plate_file(plate)
    assert plate_file is not None
    front_path = plate / "views" / "front" / "view.json"
    doc = json.loads(front_path.read_text(encoding="utf-8"))
    anchor = doc["mouthQA"]["anchor"]
    face = doc["mouthQA"]["face"]
    anchor["view"] = "left"
    anchor["x"] = int(face[0]) + 8
    front_path.write_text(json.dumps(doc), encoding="utf-8")
    newer = plate_file.stat().st_mtime_ns + 5_000_000_000
    os.utime(plate_file, ns=(newer, newer))
    older = newer - 10_000_000_000
    for name in ("front", "left", "right"):
        spec = plate / "views" / name / "view.json"
        os.utime(spec, ns=(older, older))
    assert spec.stat().st_mtime_ns < plate_file.stat().st_mtime_ns
    assert rig._einstein_views_ready(plate)

    def refuse_paint(*_args, **_kwargs):
        raise AssertionError("a complete photographed cut must not be repainted")

    monkeypatch.setattr("products.animind_core.portrait.paint", refuse_paint)
    built = _einstein()
    assert built["generator"] == "cached-plate"
    assert built["model"] == rig.EINSTEIN_PLATE_ID
    assert "not a midline bust" in (built.get("generatorNote") or "")
    assert built["qa"]["costUsd"] == 0.0
    skin = characters.puppets_dir() / built["id"]
    kept = json.loads((skin / "views" / "front" / "view.json").read_text(encoding="utf-8"))
    assert kept["mouthQA"]["anchor"]["view"] == "left"
    again = avatar.rerig_from_plate(
        plate,
        description="Albert Einstein",
        url=lambda path: path.name,
        character_id=rig.EINSTEIN_PLATE_ID,
        name="Albert Einstein",
        edit=False,
    )
    assert again["qa"]["costUsd"] == 0.0
    assert again["frontShot"] == "facing_front"


def test_a_valid_cached_plate_is_copied_and_not_repainted(tmp_path, monkeypatch):
    _offline(monkeypatch, tmp_path)
    _refuse_image(monkeypatch)
    plate = tmp_path / "assets" / "puppets" / rig.EINSTEIN_PLATE_ID
    make_plate(plate)
    marker = plate / "views" / "front" / "kept.txt"
    marker.write_text("photographed", encoding="utf-8")
    found, report = rig.locate_einstein_plate()
    assert found == plate
    assert any(row["ready"] and row["path"] == str(plate) for row in report)

    def refuse_paint(*_args, **_kwargs):
        raise AssertionError("a valid cached plate must not be repainted")

    monkeypatch.setattr("products.animind_core.portrait.paint", refuse_paint)
    built = _einstein()
    assert built["generator"] == "cached-plate"
    assert built["model"] == rig.EINSTEIN_PLATE_ID
    skin = characters.puppets_dir() / built["id"]
    assert skin != plate
    assert (skin / "views" / "front" / "kept.txt").read_text(encoding="utf-8") == "photographed"
    assert built["qa"]["costUsd"] == 0.0
    gates = qa.run(skin)
    for key in ("mouthAnchor", "landmarks", "mouthOpen", "skin"):
        assert gates[key]["pass"], gates[key]


def test_build_rig_still_asks_gemini_when_a_key_is_configured(tmp_path, monkeypatch):
    _offline(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "gemini_available", lambda: True)
    monkeypatch.setattr(rig, "locate_einstein_plate", lambda: (None, []))

    def generate_shots(*_args, **_kwargs):
        raise RuntimeError("paid plate")

    monkeypatch.setattr(rig, "generate_shots", generate_shots)
    with pytest.raises(RuntimeError, match="paid plate"):
        rig.build_rig("Albert Einstein", tmp_path / "paid", lambda path: path.name)


def test_a_dead_gemini_key_does_not_draw_einstein(tmp_path, monkeypatch):
    _offline(monkeypatch, tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setattr(settings, "gemini_available", lambda: True)

    def boom(*_args, **_kwargs):
        raise RuntimeError("402 RESOURCE_EXHAUSTED. Your prepayment credits are depleted.")

    monkeypatch.setattr(rig, "build_rig", boom)
    with pytest.raises(rig.EinsteinPlateMissing) as caught:
        _einstein()
    _assert_names_the_plate_and_paths(caught.value, tmp_path)
    assert list(characters.puppets_dir().glob("*/character.json")) == []


def test_is_einstein_matches_the_persona_not_every_albert():
    assert rig.is_einstein("Albert Einstein")
    assert rig.is_einstein("einstein")
    assert rig.is_einstein("young einstein parody")
    assert not rig.is_einstein("Albert Camus")
    assert not rig.is_einstein("a teacher")
