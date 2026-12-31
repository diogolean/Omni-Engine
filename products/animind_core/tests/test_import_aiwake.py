"""Aiwake import maps mouths by filename, never by the order files appear on disk."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from products.animind_core.import_aiwake import import_backgrounds, import_puppet, score_robot
from products.animind_core.import_aiwake.mapping import (
    EXPRESSION_ALIASES,
    EXPRESSION_FILES,
    VISEME_FILES,
)
from products.animind_core.matrix import contract, pack


def _png(path: Path, size: tuple[int, int], colour: tuple[int, int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", size, colour).save(path)


def _skin(root: Path) -> Path:
    folder = root / "demo_cyborg"
    (folder / "views" / "facing_front").mkdir(parents=True)
    _png(folder / "views" / "facing_front" / "head.png", (80, 90), (40, 80, 120, 255))
    _png(folder / "views" / "facing_front" / "body.png", (100, 120), (20, 20, 30, 255))
    _png(folder / "views" / "facing_front" / "eyelid_half.png", (80, 90), (10, 10, 10, 180))
    _png(folder / "views" / "facing_front" / "eyelid_blink.png", (80, 90), (10, 10, 10, 220))
    mouths = folder / "mouths" / "prod" / "front"
    # Write in reverse name order so a directory listing cannot be the mapping.
    for name, colour in (
        ("mouth_triumph.png", (200, 40, 40, 255)),
        ("mouth_smug.png", (180, 40, 40, 255)),
        ("mouth_shock.png", (160, 40, 40, 255)),
        ("mouth_sad.png", (140, 40, 40, 255)),
        ("mouth_neutral.png", (120, 40, 40, 255)),
        ("mouth_angry.png", (100, 40, 40, 255)),
        ("mouth_X.png", (80, 40, 40, 255)),
        ("mouth_H.png", (70, 40, 40, 255)),
        ("mouth_G.png", (60, 40, 40, 255)),
        ("mouth_F.png", (50, 40, 40, 255)),
        ("mouth_E.png", (40, 40, 40, 255)),
        ("mouth_D.png", (30, 40, 40, 255)),
        ("mouth_C.png", (20, 40, 40, 255)),
        ("mouth_B.png", (10, 40, 40, 255)),
        ("mouth_A.png", (5, 40, 40, 255)),
        ("mouth_O.png", (1, 1, 1, 255)),
    ):
        _png(mouths / name, (32, 32), colour)
    _png(folder / "eyebrows" / "eyebrow_left.png", (20, 6), (8, 8, 8, 255))
    _png(folder / "eyebrows" / "eyebrow_right.png", (20, 6), (8, 8, 8, 255))
    manifest = {
        "character_id": "demo_cyborg",
        "name": "DEMO",
        "auto_dock": {"canvas": [240, 400]},
        "views": {
            "facing_front": {
                "head": "views/facing_front/head.png",
                "body": "views/facing_front/body.png",
                "head_xy": [40, 30],
                "body_xy": [20, 160],
                "facial_rig": {
                    "eyes_lids": {
                        "half_asset": "views/facing_front/eyelid_half.png",
                        "full_asset": "views/facing_front/eyelid_blink.png",
                        "left": {"center": [22, 28], "radius": 8},
                        "right": {"center": [52, 28], "radius": 8},
                    },
                    "eyebrows": {
                        "left": {"center": [22, 16], "width": 20, "offset_x": 0, "offset_y": 0},
                        "right": {"center": [52, 16], "width": 20, "offset_x": 0, "offset_y": 0},
                    },
                    "mouth": {
                        "center": [40, 62],
                        "rot_deg": 0.0,
                        "target_width": 32,
                        "asset_dir": "mouths/prod/front",
                    },
                },
            }
        },
    }
    (folder / "puppet.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def test_mapping_tables_name_every_canonical_slot():
    assert set(VISEME_FILES) == set(contract.VISEMES)
    assert set(EXPRESSION_FILES) == set(contract.EXPRESSION_ORDER)
    assert VISEME_FILES["X"] == "mouth_X.png"
    assert EXPRESSION_FILES["happy"][0] == "mouth_triumph.png"
    assert EXPRESSION_FILES["surprised"][0] == "mouth_shock.png"
    assert EXPRESSION_FILES["smug_smile"][0] == "mouth_smug.png"


def test_import_uses_filenames_not_directory_order(tmp_path):
    source = tmp_path / "puppets"
    _skin(source)
    dest = import_puppet("demo_cyborg", source=source, dest=tmp_path / "pack")
    view = json.loads((dest / "views" / "front" / "view.json").read_text(encoding="utf-8"))
    assert set(view["visemes"]) == set(contract.VISEMES)
    assert view["expressions"]["happy"]["name"] == "expression_happy"
    assert view["expressions"]["smug_smile"]["name"] == "expression_smug_smile"
    assert view["expressions"]["surprised"]["name"] == "expression_surprised"
    assert view["expressions"]["ironic"]["alias"] is True
    assert view["expressions"]["ironic"]["aliasOf"] == "smug_smile"
    assert view["expressions"]["stressed_grimace"]["aliasOf"] == "angry"
    assert view["expressions"]["thoughtful"]["aliasOf"] == "neutral"
    assert view["aliases"]["ironic"]["art"] == "existing"
    assert EXPRESSION_ALIASES["ironic"] == ("smug_smile",)
    loaded = pack.load(dest)
    assert loaded.eyes_track is False
    assert loaded.views["front"].mouth("A") is not None
    assert loaded.views["front"].mouth("happy") is not None
    assert "profile" not in loaded.views
    missing = json.loads((dest / "import.json").read_text(encoding="utf-8"))["missing"]
    assert "view" in missing["profile"]
    assert "rest_ironic" not in missing["front"]
    character = json.loads((dest / "character.json").read_text(encoding="utf-8"))
    assert character["eyesTrack"] is False
    assert character["schema"] == contract.SCHEMA
    assert character["mouthProfile"] == "robot_capsule"
    record = score_robot(dest)
    assert record["mouthProfile"] == "robot_capsule"
    assert record["profileOptional"] is True
    assert "profile" not in record["views"]
    assert record["aliases"]["front"]["ironic"]["of"] == "smug_smile"
    # The fixture only has a front view, so the three-view robot profile is not ready.
    assert record["ready"] is False
    assert "views_complete" in record["failedGates"]


def test_missing_mouth_stays_missing(tmp_path):
    source = tmp_path / "puppets"
    folder = _skin(source)
    (folder / "mouths" / "prod" / "front" / "mouth_D.png").unlink()
    dest = import_puppet("demo_cyborg", source=source, dest=tmp_path / "pack")
    view = json.loads((dest / "views" / "front" / "view.json").read_text(encoding="utf-8"))
    assert "D" not in view["visemes"]
    assert pack.load(dest).views["front"].mouth("D") is None


def test_backgrounds_copy_only_files_that_exist(tmp_path):
    source = tmp_path / "puppets" / "shared_backgrounds"
    source.mkdir(parents=True)
    _png(source / "aiwake_arena_panorama_v2.png", (16, 9), (30, 40, 50, 255))
    catalog = import_backgrounds(tmp_path / "puppets", tmp_path / "backgrounds")
    assert catalog["imported"][0]["id"] == "aiwake_arena_panorama_v2"
    assert "arena_04_clockwork_foundry" in catalog["missing"]
    assert (tmp_path / "backgrounds" / "aiwake_arena_panorama_v2.png").is_file()


def test_character_id_must_be_a_folder_name(tmp_path):
    source = tmp_path / "puppets"
    folder = _skin(source)
    manifest = json.loads((folder / "puppet.json").read_text(encoding="utf-8"))
    manifest["character_id"] = "../escape"
    (folder / "puppet.json").write_text(json.dumps(manifest), encoding="utf-8")
    dest_root = tmp_path / "imports"
    try:
        import_puppet("demo_cyborg", source=source, dest=dest_root / "pack")
    except ValueError as exc:
        assert "character_id" in str(exc)
    else:
        raise AssertionError("character_id with a path was accepted")
    assert not (tmp_path / "escape").exists()
    assert not dest_root.exists()


def test_image_paths_cannot_leave_the_source(tmp_path):
    source = tmp_path / "puppets"
    folder = _skin(source)
    secret = tmp_path / "secret.png"
    _png(secret, (80, 90), (255, 0, 255, 255))
    manifest = json.loads((folder / "puppet.json").read_text(encoding="utf-8"))
    view = manifest["views"]["facing_front"]
    view["body"] = str(secret)
    (folder / "views" / "facing_front" / "eyelid_half.png").unlink()
    view["facial_rig"]["eyes_lids"]["half_asset"] = "views/facing_front/escape_half.png"
    (folder / "views" / "facing_front" / "escape_half.png").symlink_to(secret)
    view["facial_rig"]["mouth"]["asset_dir"] = "../mouths"
    (folder / "puppet.json").write_text(json.dumps(manifest), encoding="utf-8")
    dest = import_puppet("demo_cyborg", source=source, dest=tmp_path / "pack")
    written = json.loads((dest / "views" / "front" / "view.json").read_text(encoding="utf-8"))
    names = {layer["name"] for layer in written["layers"]}
    assert "torso" not in names
    assert "eyes_half" not in names
    _assert_no_secret(dest)

    view["head"] = "../secret.png"
    (folder / "puppet.json").write_text(json.dumps(manifest), encoding="utf-8")
    escaped = tmp_path / "escaped"
    try:
        import_puppet("demo_cyborg", source=source, dest=escaped)
    except (ValueError, FileNotFoundError):
        pass
    _assert_no_secret(escaped)
    assert secret.is_file()


def _assert_no_secret(folder: Path) -> None:
    if not folder.exists():
        return
    for path in folder.rglob("*.png"):
        pixel = Image.open(path).convert("RGBA").getpixel((0, 0))
        assert pixel != (255, 0, 255, 255)


def test_destination_is_cleared_only_for_a_previous_import(tmp_path):
    source = tmp_path / "puppets"
    folder = _skin(source)
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    marker = occupied / "keep.txt"
    marker.write_text("stay", encoding="utf-8")
    try:
        import_puppet("demo_cyborg", source=source, dest=occupied)
    except ValueError as exc:
        assert "import.json" in str(exc)
    else:
        raise AssertionError("a destination without import.json was deleted")
    assert marker.read_text(encoding="utf-8") == "stay"

    try:
        import_puppet("demo_cyborg", source=source, dest=folder)
    except ValueError as exc:
        assert "overlaps" in str(exc)
    else:
        raise AssertionError("the source folder was accepted as the destination")
    assert (folder / "puppet.json").is_file()

    nested = folder / "inside"
    try:
        import_puppet("demo_cyborg", source=source, dest=nested)
    except ValueError as exc:
        assert "overlaps" in str(exc)
    else:
        raise AssertionError("a destination inside the source was accepted")
    assert not nested.exists()

    pack_dir = import_puppet("demo_cyborg", source=source, dest=tmp_path / "pack")
    again = import_puppet("demo_cyborg", source=source, dest=pack_dir)
    assert (again / "import.json").is_file()
    assert (again / "views" / "front" / "head.png").is_file()


def test_procedural_brows_survive_a_second_import(tmp_path):
    source = tmp_path / "puppets"
    folder = _skin(source)
    (folder / "eyebrows" / "eyebrow_left.png").unlink()
    (folder / "eyebrows" / "eyebrow_right.png").unlink()
    manifest = json.loads((folder / "puppet.json").read_text(encoding="utf-8"))
    manifest["brows"] = {"ink_color": "#242526"}
    eyebrows = manifest["views"]["facing_front"]["facial_rig"]["eyebrows"]
    eyebrows["style"] = "ink"
    for side, tilt in (("left", 5.0), ("right", -5.0)):
        eyebrows[side].update({
            "shape": "taper",
            "scale_x": 1.0,
            "width_scale": 1.0,
            "width_delta": 0,
            "stroke_scale": 1.8,
            "neutral_tilt": tilt,
        })
    (folder / "puppet.json").write_text(json.dumps(manifest), encoding="utf-8")
    dest = import_puppet("demo_cyborg", source=source, dest=tmp_path / "pack")
    left = dest / "views" / "front" / "brow_left.png"
    right = dest / "views" / "front" / "brow_right.png"
    assert left.is_file() and right.is_file()
    assert _drawn(left) and _drawn(right)
    assert left.read_bytes() != right.read_bytes()
    view = json.loads((dest / "views" / "front" / "view.json").read_text(encoding="utf-8"))
    names = {layer["name"] for layer in view["layers"]}
    assert {"brow_left", "brow_right"} <= names
    missing = json.loads((dest / "import.json").read_text(encoding="utf-8"))["missing"]["front"]
    assert "brow_left" not in missing and "brow_right" not in missing

    again = import_puppet("demo_cyborg", source=source, dest=dest)
    assert _drawn(again / "views" / "front" / "brow_left.png")
    assert _drawn(again / "views" / "front" / "brow_right.png")


def _drawn(path: Path) -> bool:
    alpha = Image.open(path).convert("RGBA").getchannel("A")
    return alpha.getextrema()[1] > 0


def test_background_symlink_is_not_copied(tmp_path):
    source = tmp_path / "puppets" / "shared_backgrounds"
    source.mkdir(parents=True)
    secret = tmp_path / "secret.png"
    _png(secret, (16, 9), (255, 0, 255, 255))
    (source / "aiwake_arena_panorama_v2.png").symlink_to(secret)
    catalog = import_backgrounds(tmp_path / "puppets", tmp_path / "backgrounds")
    assert "aiwake_arena_panorama_v2" in catalog["missing"]
    assert not (tmp_path / "backgrounds" / "aiwake_arena_panorama_v2.png").exists()
    _assert_no_secret(tmp_path / "backgrounds")


def test_symlink_destination_is_rejected(tmp_path):
    source = tmp_path / "puppets"
    _skin(source)
    outside = tmp_path / "outside"
    outside.mkdir()
    marker = outside / "keep.txt"
    marker.write_text("stay", encoding="utf-8")
    dest = tmp_path / "pack"
    dest.symlink_to(outside)
    try:
        import_puppet("demo_cyborg", source=source, dest=dest)
    except ValueError as exc:
        assert "symlink" in str(exc)
    else:
        raise AssertionError("a symlink destination was accepted")
    assert marker.read_text(encoding="utf-8") == "stay"
    assert not (outside / "import.json").exists()

    bg_dest = tmp_path / "backgrounds"
    bg_dest.symlink_to(outside)
    arenas = tmp_path / "puppets" / "shared_backgrounds"
    arenas.mkdir()
    _png(arenas / "aiwake_arena_panorama_v2.png", (16, 9), (30, 40, 50, 255))
    try:
        import_backgrounds(tmp_path / "puppets", bg_dest)
    except ValueError as exc:
        assert "symlink" in str(exc)
    else:
        raise AssertionError("a symlink background destination was accepted")
    assert not (outside / "aiwake_arena_panorama_v2.png").exists()


def test_failed_import_removes_the_partial_pack(tmp_path, monkeypatch):
    source = tmp_path / "puppets"
    _skin(source)
    dest = tmp_path / "pack"

    def boom(folder, write=True):
        raise RuntimeError("score failed")

    monkeypatch.setattr("products.animind_core.import_aiwake.robot.score", boom)
    try:
        import_puppet("demo_cyborg", source=source, dest=dest)
    except RuntimeError:
        pass
    else:
        raise AssertionError("a failed score left the import standing")
    assert not dest.exists()
    monkeypatch.undo()
    again = import_puppet("demo_cyborg", source=source, dest=dest)
    assert (again / "import.json").is_file()
    assert not (again / "import.json.tmp").exists()


def test_alias_is_not_written_when_the_source_mouth_is_missing(tmp_path):
    source = tmp_path / "puppets"
    folder = _skin(source)
    (folder / "mouths" / "prod" / "front" / "mouth_smug.png").unlink()
    dest = import_puppet("demo_cyborg", source=source, dest=tmp_path / "pack")
    view = json.loads((dest / "views" / "front" / "view.json").read_text(encoding="utf-8"))
    assert "smug_smile" not in view["expressions"]
    assert "ironic" not in view["expressions"]
    assert "ironic" not in view["aliases"]
