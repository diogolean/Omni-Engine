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


def test_alias_is_not_written_when_the_source_mouth_is_missing(tmp_path):
    source = tmp_path / "puppets"
    folder = _skin(source)
    (folder / "mouths" / "prod" / "front" / "mouth_smug.png").unlink()
    dest = import_puppet("demo_cyborg", source=source, dest=tmp_path / "pack")
    view = json.loads((dest / "views" / "front" / "view.json").read_text(encoding="utf-8"))
    assert "smug_smile" not in view["expressions"]
    assert "ironic" not in view["expressions"]
    assert "ironic" not in view["aliases"]
