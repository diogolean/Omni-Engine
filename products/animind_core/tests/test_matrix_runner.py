"""The matrix runner scores a folder and writes the record. Packs stay outside git."""
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from products.animind_core.matrix import contract, gates, pack, repair, settle


def handoff_dir() -> Path:
    """Pack root. ``ANIMIND_PUPPETS_DIR`` or ``HANDOFF_DIR`` wins over the local default."""
    for key in ("ANIMIND_PUPPETS_DIR", "HANDOFF_DIR"):
        value = os.environ.get(key)
        if value:
            return Path(value)
    return Path("/tmp/w")


def _pack(relative: str, env_name: str) -> Path:
    override = os.environ.get(env_name)
    if override:
        return Path(override)
    return handoff_dir() / relative


HANDOFF = handoff_dir()
EINSTEIN = _pack("einstein_puppets_p26/assets/puppets/albert_einstein", "ANIMIND_EINSTEIN_PACK")
NEWTON = _pack("newton_puppets_p26/assets/puppets/isaac_newton", "ANIMIND_NEWTON_PACK")
PLATE = _pack("plate/albert_einstein_ca8386e2", "ANIMIND_PLATE_PACK")


def test_repair_refusal_follows_the_library_path(tmp_path, monkeypatch):
    library = tmp_path / "library"
    filed = _write_pack(library / "isaac_newton", head=True, open_eye=True)
    copy = _write_pack(tmp_path / "isaac_newton", head=True, open_eye=True)
    monkeypatch.setenv("ANIMIND_APPROVED_PACKS", str(library))
    assert settle.approved(filed)
    assert not settle.approved(copy)
    with pytest.raises(ValueError, match="approved art"):
        settle.settle(filed, tmp_path / "refused", do_repair=True)
    record = settle.settle(copy, tmp_path / "repaired", do_repair=True)
    assert record["schema"] == contract.SCHEMA


def test_pack_paths_follow_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("ANIMIND_PUPPETS_DIR", str(tmp_path))
    monkeypatch.delenv("HANDOFF_DIR", raising=False)
    monkeypatch.delenv("ANIMIND_EINSTEIN_PACK", raising=False)
    assert handoff_dir() == tmp_path
    assert _pack("einstein_puppets_p26/assets/puppets/albert_einstein", "ANIMIND_EINSTEIN_PACK") == (
        tmp_path / "einstein_puppets_p26/assets/puppets/albert_einstein"
    )
    direct = tmp_path / "albert_einstein"
    monkeypatch.setenv("ANIMIND_EINSTEIN_PACK", str(direct))
    assert _pack("unused", "ANIMIND_EINSTEIN_PACK") == direct


def test_record_accepts_web_view_ids():
    record = {
        "schema": contract.SCHEMA,
        "version": contract.VERSION,
        "eyesTrack": True,
        "ready": False,
        "views": {
            "front": {"eyeLine": 1, "chin": 2, "face": 1, "mouth": [0, 0], "eyes": []},
            "three_quarter_left": {"eyeLine": 1, "chin": 2, "face": 1, "mouth": [0, 0], "eyes": []},
            "three_quarter_right": {"eyeLine": 1, "chin": 2, "face": 1, "mouth": [0, 0], "eyes": []},
            "profile": {"eyeLine": 1, "chin": 2, "face": 1, "mouth": [0, 0], "eyes": []},
        },
    }
    assert contract.problems(record) == []


@pytest.mark.skipif(not EINSTEIN.is_dir(), reason="validated Einstein pack is not in this checkout")
def test_validated_einstein_is_scored_as_filed(tmp_path):
    record = settle.settle(EINSTEIN, tmp_path, do_repair=False)
    assert (tmp_path / "matrix_sheet.png").is_file()
    if "profile" not in record["views"]:
        assert not record["ready"]
        assert "views_complete" in record["failedGates"]
    else:
        assert "views_complete" not in record["failedGates"]


@pytest.mark.skipif(not NEWTON.is_dir(), reason="validated Newton pack is not in this checkout")
def test_newton_passes_after_offline_repair(tmp_path):
    filed = settle.settle(NEWTON, tmp_path / "filed", do_repair=False)
    assert not filed["ready"]
    copied = tmp_path / "newton_copy"
    shutil.copytree(NEWTON, copied)
    for suffix in ("front", "profile"):
        sibling = NEWTON.parent / f"{NEWTON.name}_{suffix}"
        if sibling.is_dir():
            shutil.copytree(sibling, copied.parent / f"{copied.name}_{suffix}")
    repaired = settle.settle(copied, tmp_path / "repaired", do_repair=True)
    assert (tmp_path / "repaired" / "matrix_sheet.png").is_file()
    # Original mouths stay. Repair places them and does not redraw the art.
    assert "mouth_anchor" not in repaired["failedGates"]
    assert "mouth_inside" not in repaired["failedGates"]
    assert "mouth_style" in repaired["failedGates"]
    from products.animind_core.matrix import pack as pack_mod

    filed_pack = pack_mod.load(NEWTON)
    placed = pack_mod.load(tmp_path / "repaired")
    for name, view in filed_pack.views.items():
        after = placed.views[name]
        if gates.seam_detect(view).passed and gates.blur_patch(view).passed:
            assert np.array_equal(view.head_canvas, after.head_canvas)
        else:
            assert gates.seam_detect(after).passed
            assert gates.blur_patch(after).passed
    assert "smug_smile" not in placed.views["profile"].expressions
    assert "stressed_grimace" not in placed.views["profile"].expressions
    named = tmp_path / "isaac_newton"
    shutil.copytree(NEWTON, named)
    for suffix in ("front", "profile"):
        sibling = NEWTON.parent / f"{NEWTON.name}_{suffix}"
        if sibling.is_dir():
            shutil.copytree(sibling, named.parent / f"{named.name}_{suffix}")
    again = settle.settle(named, tmp_path / "named", do_repair=True)
    assert not again["ready"]
    assert again["failedGates"]


@pytest.mark.skipif(not PLATE.is_dir(), reason="refused plate is not in this checkout")
def test_refused_plate_is_not_a_front(tmp_path):
    record = settle.settle(PLATE, tmp_path, do_repair=False)
    assert not record["ready"]
    assert "true_front" in record["failedGates"]


def _sprite(path: Path, box: tuple[int, int, int, int], colour: tuple[int, int, int, int]) -> dict:
    from PIL import Image, ImageDraw

    image = Image.new("RGBA", (box[2], box[3]), (0, 0, 0, 0))
    ImageDraw.Draw(image).ellipse((0, 0, box[2] - 1, box[3] - 1), fill=colour)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return {"url": path.name, "x": box[0], "y": box[1], "w": box[2], "h": box[3]}


def _write_view(folder: Path, *, head: bool, open_eye: bool) -> None:
    """A drawn bust. ``head`` and ``open_eye`` drop those parts for the incomplete pack."""
    import json

    folder.mkdir(parents=True, exist_ok=True)
    layers = []
    parts = {
        "torso": ((40, 220, 160, 180), (70, 70, 80, 255)),
        "neck": ((100, 200, 40, 40), (210, 170, 140, 255)),
        "eyes_half": ((70, 108, 100, 16), (210, 170, 140, 255)),
        "eyes_closed": ((70, 104, 100, 24), (210, 170, 140, 255)),
        "brow_left": ((68, 88, 40, 10), (40, 30, 24, 255)),
        "brow_right": ((132, 88, 40, 10), (40, 30, 24, 255)),
    }
    if head:
        parts["head"] = ((50, 40, 140, 180), (214, 176, 146, 255))
    if open_eye:
        parts["eye_white"] = ((74, 108, 92, 22), (245, 245, 245, 255))
        parts["eye_socket"] = ((74, 108, 92, 22), (255, 255, 255, 255))
        parts["iris"] = ((86, 110, 18, 18), (90, 60, 40, 255))
        parts["eyes"] = parts["eye_white"]
    for name, (box, colour) in parts.items():
        row = _sprite(folder / f"{name}.png", box, colour)
        layers.append({"name": name, **row, "z": len(layers)})
    visemes = {}
    for code in contract.VISEMES:
        height = 8 if code == "X" else 22
        visemes[code] = {"name": f"mouth_{code}", **_sprite(folder / "mouths" / f"{code}.png", (96, 168, 48, height), (80, 30, 30, 255)), "url": f"mouths/{code}.png", "z": 10}
    expressions = {}
    for name in contract.EXPRESSION_ORDER:
        expressions[name] = {"name": f"expression_{name}", **_sprite(folder / "expressions" / f"{name}.png", (96, 168, 48, 10), (80, 30, 30, 255)), "url": f"expressions/{name}.png", "z": 10}
    (folder / "view.json").write_text(json.dumps({
        "canvas": {"w": 240, "h": 400},
        "layers": layers,
        "visemes": visemes,
        "expressions": expressions,
        "mouthQA": {"irises": [[95, 119], [145, 119]], "mouthless": True},
    }), encoding="utf-8")


def _write_pack(root: Path, *, head: bool, open_eye: bool) -> Path:
    for name in contract.REQUIRED_VIEWS:
        _write_view(root / "views" / name, head=head, open_eye=open_eye)
    return root


def test_synthetic_pack_is_scored(tmp_path):
    pack_dir = _write_pack(tmp_path / "synthetic", head=True, open_eye=True)
    record = settle.settle(pack_dir, tmp_path / "score", do_repair=False)
    assert record["schema"] == contract.SCHEMA
    assert record["checks"]
    assert (tmp_path / "score" / "matrix_sheet.png").is_file()
    assert "head" not in " ".join(item["note"] for item in record["failed"] if item["gate"] == "completeness")


def test_sheet_marks_front_derived_mouths_and_a_provisional_body():
    from products.animind_core.matrix import gates, sheet

    checks = [
        gates.Check("side_mouths", "pack", False, 2, 0, "three-quarter mouths are the front set: left, right"),
        gates.Check("body", "left", False, True, False, "provisional torso"),
    ]
    assert sheet._failed(checks, "left", {"group": "mouth", "label": "X"})
    assert sheet._failed(checks, "left", {"group": "eyes", "label": "open"})
    assert not sheet._failed(checks, "front", {"group": "eyes", "label": "open"})


def test_charge_rebuild_mirrors_right_mouths_and_stays_unready(tmp_path):
    from products.animind_core.matrix import charge

    heads = handoff_dir() / "einstein_charge_v1_approved_2026-11-03" / "einstein_v1"
    mouths = handoff_dir() / "p82"
    if not (heads / "head_front.png").is_file() or not (mouths / "front_mouth_smile_X.png").is_file():
        pytest.skip("charge heads or p82 mouths are not in this checkout")
    built = charge.build(heads, mouths)
    left, right = built.views["left"].mouth("X"), built.views["right"].mouth("X")
    assert left is not None and right is not None
    assert left.image.tobytes() != right.image.tobytes()
    charge.rebuild(heads, mouths, tmp_path / "built")
    record = settle.settle(tmp_path / "built", tmp_path / "charge", do_repair=False)
    assert not record["ready"]
    assert "views_complete" in record["failedGates"]
    assert "side_mouths" in record["failedGates"]
    assert "body" in record["failedGates"]


def test_profile_repair_redraws_thin_mouths_with_real_height(tmp_path):
    from dataclasses import replace

    from products.animind_core.matrix import pack, repair
    from products.animind_core.matrix.pack import Sprite

    pack_dir = _write_pack(tmp_path / "thin_profile", head=True, open_eye=True)
    view = pack.load_view(pack_dir / "views" / "profile", "profile")
    thin = Sprite(__import__("PIL").Image.new("RGBA", (40, 1), (80, 30, 30, 255)), 96, 172)
    view = replace(view, visemes={**view.visemes, "X": thin, "A": thin}, expressions={**view.expressions, "neutral": thin, "smug_smile": thin})
    drawn = repair.visemes(view)
    assert drawn is not None
    filled = repair.rests(drawn)
    assert filled is not None
    face = filled.face
    assert face is not None
    for name in ("X", "A"):
        sprite = filled.mouth(name)
        assert sprite is not None and sprite.box is not None
        assert (sprite.box[3] - sprite.box[1]) / face.height >= contract.LIMITS.mouth_min_height
    for name in ("neutral", "smug_smile", "thoughtful"):
        sprite = filled.expressions.get(name)
        assert sprite is not None and sprite.box is not None
        assert (sprite.box[3] - sprite.box[1]) >= 2
        assert (sprite.box[3] - sprite.box[1]) / face.height >= contract.LIMITS.mouth_min_height


def test_rests_do_not_copy_a_thin_mouth(tmp_path):
    from dataclasses import replace

    from products.animind_core.matrix import pack, repair
    from products.animind_core.matrix.pack import Sprite

    pack_dir = _write_pack(tmp_path / "thin", head=True, open_eye=True)
    view = pack.load_view(pack_dir / "views" / "profile", "profile")
    thin = Sprite(__import__("PIL").Image.new("RGBA", (40, 1), (80, 30, 30, 255)), 96, 172)
    view = replace(view, visemes={**view.visemes, "X": thin}, expressions={})
    made = repair.rests(view)
    assert made is not None
    assert "neutral" not in made.expressions
    assert "ironic" not in made.expressions
    assert "thoughtful" not in made.expressions


def test_clean_mouth_removes_a_profile_line(tmp_path):
    import json

    from PIL import Image, ImageDraw

    from products.animind_core.matrix import gates, pack, repair

    pack_dir = _write_pack(tmp_path / "lined", head=True, open_eye=True)
    view_dir = pack_dir / "views" / "profile"
    head = Image.open(view_dir / "head.png").convert("RGBA")
    ImageDraw.Draw(head).line((40, 132, 120, 132), fill=(40, 20, 16, 255), width=3)
    head.save(view_dir / "head.png")
    doc = json.loads((view_dir / "view.json").read_text(encoding="utf-8"))
    doc["mouthQA"]["mouthless"] = True
    (view_dir / "view.json").write_text(json.dumps(doc), encoding="utf-8")
    view = pack.load_view(view_dir, "profile")
    before = gates.erased_mouth_stats(view)
    assert before is not None and before[0] > contract.LIMITS.ghost_ink
    cleaned = repair.clean_mouth(view)
    assert cleaned is not None
    after = gates.erased_mouth_stats(cleaned)
    assert after is not None and after[0] <= contract.LIMITS.ghost_ink


def test_one_pixel_mouth_fails_completeness_and_mouth_open(tmp_path):
    import json

    from PIL import Image

    pack_dir = _write_pack(tmp_path / "flat_mouth", head=True, open_eye=True)
    view = pack_dir / "views" / "front"
    Image.new("RGBA", (48, 1), (80, 30, 30, 255)).save(view / "mouths" / "X.png")
    doc = json.loads((view / "view.json").read_text(encoding="utf-8"))
    doc["visemes"]["X"]["h"] = 1
    (view / "view.json").write_text(json.dumps(doc), encoding="utf-8")
    record = settle.settle(pack_dir, tmp_path / "score", do_repair=False)
    assert not record["ready"]
    notes = " ".join(item["note"] for item in record["failed"] if item["view"] == "front")
    assert "mouth_X" in notes
    assert any(item["gate"] == "mouth_open" and item["view"] == "front" and "X" in item["note"] for item in record["failed"])


def test_mouth_off_the_skin_fails_mouth_inside(tmp_path):
    import json

    pack_dir = _write_pack(tmp_path / "off_skin", head=True, open_eye=True)
    view = pack_dir / "views" / "front"
    doc = json.loads((view / "view.json").read_text(encoding="utf-8"))
    doc["visemes"]["D"]["x"] = 8
    (view / "view.json").write_text(json.dumps(doc), encoding="utf-8")
    record = settle.settle(pack_dir, tmp_path / "score", do_repair=False)
    assert any(item["gate"] == "mouth_inside" and item["view"] == "front" for item in record["failed"])


def test_flat_black_side_mouth_fails_mouth_style(tmp_path):
    from PIL import Image, ImageDraw

    pack_dir = _write_pack(tmp_path / "flat_side", head=True, open_eye=True)
    front = pack_dir / "views" / "front" / "mouths" / "D.png"
    image = Image.open(front).convert("RGBA")
    ImageDraw.Draw(image).rectangle((8, 4, 28, 10), fill=(240, 236, 230, 255))
    image.save(front)
    left = pack_dir / "views" / "left" / "mouths" / "D.png"
    Image.new("RGBA", Image.open(left).size, (18, 10, 12, 255)).save(left)
    record = settle.settle(pack_dir, tmp_path / "score", do_repair=False)
    notes = " ".join(item["note"] for item in record["failed"] if item["gate"] == "mouth_style" and item["view"] == "left")
    assert "flat black" in notes or "no teeth" in notes


@pytest.mark.skipif(not NEWTON.is_dir(), reason="validated Newton pack is not in this checkout")
def test_newton_left_mouth_lands_on_the_marked_seat(tmp_path):
    copied = tmp_path / "newton_copy"
    shutil.copytree(NEWTON, copied)
    for suffix in ("front", "profile"):
        sibling = NEWTON.parent / f"{NEWTON.name}_{suffix}"
        if sibling.is_dir():
            shutil.copytree(sibling, copied.parent / f"{copied.name}_{suffix}")
    settle.settle(copied, tmp_path / "repaired", do_repair=True)
    from products.animind_core.matrix import gates
    from products.animind_core.matrix import pack as pack_mod

    filed = pack_mod.load(NEWTON).views["left"]
    filed_mouth = filed.face.mouth
    filed_width = gates.face_width(filed)
    mark = (419.0, 802.0)
    filed_dist = ((filed_mouth[0] - mark[0]) ** 2 + (filed_mouth[1] - mark[1]) ** 2) ** 0.5
    assert filed_dist > 0.03 * filed_width, (filed_mouth, filed_dist, filed_width)

    view = pack_mod.load(tmp_path / "repaired").views["left"]
    width = gates.face_width(view)
    # Diogo's mark on this three-quarter: just under the nose tip.
    mouth = view.face.mouth
    assert mouth is not None
    dist = ((mouth[0] - mark[0]) ** 2 + (mouth[1] - mark[1]) ** 2) ** 0.5
    assert dist <= 0.03 * width, (mouth, dist, width)
    assert gates.mouth_anchor(view).passed, gates.mouth_anchor(view).note


def test_three_quarter_mouth_must_shift_toward_the_look(tmp_path):
    pack_dir = _write_pack(tmp_path / "centered", head=True, open_eye=True)
    record = settle.settle(pack_dir, tmp_path / "score", do_repair=False)
    notes = " ".join(item["note"] for item in record["failed"] if item["gate"] in {"anchors", "mouth_anchor"})
    assert "nose-chin" in notes or "no nose or chin" in notes


def test_mirrored_heads_reject_identical_side_mouths(tmp_path):
    import shutil

    from PIL import Image

    pack_dir = _write_pack(tmp_path / "mirrored", head=True, open_eye=True)
    left = pack_dir / "views" / "left"
    right = pack_dir / "views" / "right"
    head = Image.open(left / "head.png")
    head.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(right / "head.png")
    # Same mouth files on both sides.
    for code in contract.VISEMES:
        shutil.copyfile(left / "mouths" / f"{code}.png", right / "mouths" / f"{code}.png")
    for name in contract.EXPRESSION_ORDER:
        shutil.copyfile(left / "expressions" / f"{name}.png", right / "expressions" / f"{name}.png")
    record = settle.settle(pack_dir, tmp_path / "score", do_repair=False)
    assert any(
        item["gate"] == "anchors" and "identical" in item["note"]
        for item in record["failed"]
    ), record["failed"]


def test_pack_without_profile_fails_views_complete(tmp_path):
    pack_dir = tmp_path / "no_profile"
    for name in ("front", "left", "right"):
        _write_view(pack_dir / "views" / name, head=True, open_eye=True)
    record = settle.settle(pack_dir, tmp_path / "score", do_repair=False)
    assert not record["ready"]
    assert "views_complete" in record["failedGates"]
    assert any(item["gate"] == "views_complete" and "profile" in item["note"] for item in record["failed"])


def test_incomplete_pack_reports_missing_head_and_open_eye(tmp_path):
    pack_dir = _write_pack(tmp_path / "incomplete", head=False, open_eye=False)
    record = settle.settle(pack_dir, tmp_path / "score", do_repair=False)
    assert not record["ready"]
    notes = " ".join(item["note"] for item in record["failed"])
    assert "head" in notes
    assert "eye_white" in notes and "iris" in notes and "eye_socket" in notes
    assert "completeness" in record["failedGates"]


def test_app_layout_loads_four_views_and_tracks_human_eyes(tmp_path):
    import json
    import shutil

    from products.animind_core.matrix import pack

    root = tmp_path / "app_pack"
    names = {"front": "front", "left": "three-quarter", "right": "three-quarter-right", "profile": "profile"}
    views = {}
    for core, app_name in names.items():
        source = tmp_path / "src" / core
        _write_view(source, head=True, open_eye=True)
        dest = root / "layers" / app_name
        shutil.copytree(source, dest)
        doc = json.loads((source / "view.json").read_text(encoding="utf-8"))
        visemes = doc["visemes"]
        expressions = doc["expressions"]
        views[app_name] = {
            "base": f"layers/{app_name}/",
            "canvas": doc["canvas"],
            "layers": doc["layers"],
            "visemes": visemes,
            "expressions": expressions,
            "humanEyes": {"iris": [95, 119, 8]},
        }
    (root / "puppet.json").write_text(json.dumps({"views": views}), encoding="utf-8")
    found = pack.load(root)
    assert found.layout == "app"
    assert found.eyes_track is True
    assert set(found.views) == {"front", "left", "right", "profile"}
    assert found.views["left"].layer("head") is not None
    assert found.views["profile"].mouth("X") is not None


def test_newton_import_app_pack_loads_when_present():
    from products.animind_core.matrix import pack

    folder = Path("/cursor/stores/bot/handoff/newton_import/pack")
    if not (folder / "puppet.json").is_file():
        pytest.skip("newton import pack is not in this checkout")
    found = pack.load(folder)
    assert found.layout == "app"
    assert found.eyes_track is True
    assert set(found.views) == {"front", "left", "right", "profile"}


def test_after_generation_repairs_beside_the_pack(tmp_path):
    pack_dir = _write_pack(tmp_path / "fresh_character", head=True, open_eye=True)
    _paint_nose(pack_dir)
    report = settle.after_generation(pack_dir)
    assert report["schema"] == contract.SCHEMA
    written = tmp_path / "fresh_character__matrix" / "matrix.json"
    assert written.is_file()
    assert not (pack_dir / "matrix").exists()
    assert report["views"]["front"]["mouthAnchor"]["seat"]
    assert report["views"]["three_quarter_left"]["mouthScale"] == 1.15
    assert report["views"]["three_quarter_right"]["mouthScale"] == 1.15
    assert report["views"]["front"]["mouthScale"] == 1.0
    assert report["views"]["profile"]["mouthOffset"] == [0.0, 0.0]
    assert settle.generation_failures(None) == ["matrix_missing"]
    assert settle.generation_failures({"ready": False, "failedGates": ["completeness"]}) == ["matrix_completeness"]


def test_after_generation_keeps_a_settle_error(tmp_path, monkeypatch):
    pack_dir = _write_pack(tmp_path / "broken", head=True, open_eye=True)

    def boom(*_args, **_kwargs):
        raise ValueError("repair refused")

    monkeypatch.setattr(settle, "settle", boom)
    report = settle.after_generation(pack_dir)
    assert report["ready"] is False
    assert report["failedGates"] == ["matrix_error"]
    assert "repair refused" in report["note"]


def _paint_nose(pack_dir: Path) -> None:
    from PIL import Image, ImageDraw

    for name in contract.REQUIRED_VIEWS:
        path = pack_dir / "views" / name / "head.png"
        image = Image.open(path).convert("RGBA")
        draw = ImageDraw.Draw(image)
        draw.ellipse((58, 96, 82, 124), fill=(186, 140, 112, 255))
        draw.ellipse((64, 114, 76, 128), fill=(168, 118, 92, 255))
        image.save(path)


def _pack_hash(folder: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.name != "matrix.json" and not path.name.startswith("zoom_") and path.name != "matrix_sheet.png":
            digest.update(path.relative_to(folder).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def test_placed_mouths_are_deterministic_and_on_the_anchor(tmp_path):
    from products.animind_core.matrix import gates
    from products.animind_core.matrix import pack as pack_mod

    source = _write_pack(tmp_path / "source", head=True, open_eye=True)
    _paint_nose(source)
    first = settle.settle(source, tmp_path / "first", do_repair=True)
    second = settle.settle(source, tmp_path / "second", do_repair=True)
    assert _pack_hash(tmp_path / "first") == _pack_hash(tmp_path / "second")
    assert first["views"]["front"]["mouthAnchor"]["seat"]
    placed = pack_mod.load(tmp_path / "first")
    for name, view in placed.views.items():
        marks = gates.face_landmarks(view)
        assert marks is not None and view.face is not None and view.face.mouth is not None
        dist = ((view.face.mouth[0] - marks["seatX"]) ** 2 + (view.face.mouth[1] - marks["seatY"]) ** 2) ** 0.5
        assert dist <= 0.03 * marks["width"], (name, view.face.mouth, marks, dist)
        assert gates.mouth_anchor(view).passed, (name, gates.mouth_anchor(view).note)
    assert second["views"]["profile"]["mouthScale"] == 1.0


def test_mouth_scale_outside_the_range_is_refused():
    from products.animind_core.matrix import repair

    with pytest.raises(ValueError, match="mouth_scale"):
        repair.checked_scale(1.4)


def test_mouth_tune_recomposes_one_view_without_a_paid_call(tmp_path, monkeypatch):
    from products.animind_core.matrix import __main__ as matrix_cli
    from products.animind_core.matrix import pack as pack_mod

    def boom(*_args, **_kwargs):
        raise AssertionError("mouth tune must not call the image factory")

    monkeypatch.setattr("products.aiwake.animator.factory.create_puppet.generate_character_image", boom)
    source = _write_pack(tmp_path / "source", head=True, open_eye=True)
    _paint_nose(source)
    plain = settle.settle(source, tmp_path / "plain", do_repair=True)
    tuned = settle.settle(
        source, tmp_path / "tuned", do_repair=True,
        tune={"left": {"scale": 1.1, "offset": [2.0, -1.0]}},
    )
    settle.settle(
        source, tmp_path / "again", do_repair=True,
        tune={"left": {"scale": 1.1, "offset": [2.0, -1.0]}},
    )
    assert _pack_hash(tmp_path / "tuned") == _pack_hash(tmp_path / "again")
    assert _pack_hash(tmp_path / "tuned") != _pack_hash(tmp_path / "plain")
    assert tuned["views"]["three_quarter_left"]["mouthScale"] == 1.1
    assert tuned["views"]["three_quarter_left"]["mouthOffset"] == [2.0, -1.0]
    assert tuned["views"]["front"]["mouthScale"] == 1.0
    assert tuned["views"]["front"]["mouthOffset"] == [0.0, 0.0]
    placed = pack_mod.load(tmp_path / "plain")
    moved = pack_mod.load(tmp_path / "tuned")
    assert placed.views["left"].face.mouth != moved.views["left"].face.mouth
    assert placed.views["front"].face.mouth == moved.views["front"].face.mouth
    assert plain["views"]["front"]["mouthAnchor"]["seat"] == tuned["views"]["front"]["mouthAnchor"]["seat"]

    out = tmp_path / "cli"
    matrix_cli.main([
        str(source), "--place", "--out", str(out),
        "--mouth-scale", "1.1", "--mouth-offset", "2,-1", "--view", "three_quarter_left",
    ])
    cli = pack_mod.load(out)
    assert cli.views["left"].face.mouth == moved.views["left"].face.mouth
    assert cli.views["front"].face.mouth == placed.views["front"].face.mouth


def test_halo_lip_and_jaw_still_fail_a_real_defect(tmp_path):
    from PIL import Image, ImageDraw

    from products.animind_core.matrix import gates
    from products.animind_core.matrix import pack as pack_mod
    from products.animind_core.matrix.pack import Sprite

    pack_dir = _write_pack(tmp_path / "defect", head=True, open_eye=True)
    _paint_nose(pack_dir)
    head_path = pack_dir / "views" / "front" / "head.png"
    head = Image.open(head_path).convert("RGBA")
    # Head sprite origin is (50, 40). Paint only the core, so the cheek ring stays.
    ImageDraw.Draw(head).rectangle((52, 120, 88, 144), fill=(232, 206, 184, 255))
    head.save(head_path)
    view = pack_mod.load_view(pack_dir / "views" / "front", "front")
    assert not gates.mouth_halo(view).passed

    black = Image.new("RGBA", (40, 12), (18, 10, 12, 255))
    view = pack_mod.load_view(pack_dir / "views" / "left", "left")
    view.visemes["X"] = Sprite(black, 96, 168)
    assert not gates.mouth_lip(view).passed

    jagged = Image.new("RGBA", (24, 4), (0, 0, 0, 0))
    pixels = jagged.load()
    for x in range(0, 8):
        pixels[x, 1] = (40, 20, 18, 255)
    for x in range(14, 22):
        pixels[x, 2] = (40, 20, 18, 255)
    profile = pack_mod.load_view(pack_dir / "views" / "profile", "profile")
    profile.visemes["X"] = Sprite(jagged, 90, 168)
    assert not gates.mouth_lip(profile).passed

    stair = Image.open(pack_dir / "views" / "right" / "head.png").convert("RGBA")
    draw = ImageDraw.Draw(stair)
    # Head sprite origin is (50, 40). A stepped jaw below the mouth.
    draw.rectangle((20, 132, 120, 179), fill=(214, 176, 146, 255))
    for y in range(132, 178, 2):
        if (y // 2) % 2 == 0:
            draw.rectangle((20, y, 25, y + 1), fill=(0, 0, 0, 0))
    stair.save(pack_dir / "views" / "right" / "head.png")
    found = pack_mod.load(pack_dir)
    notes = " ".join(check.note for check in gates.jaw_edge(found) if not check.passed)
    assert "chin contour" in notes


def test_mouth_generation_dry_run_counts_cost_without_a_paid_call(tmp_path, monkeypatch):
    from products.animind_core.matrix import generate

    pack_dir = _write_pack(tmp_path / "plan", head=True, open_eye=True)

    def boom(*_args, **_kwargs):
        raise AssertionError("dry-run must not call the image factory")

    monkeypatch.setattr("products.aiwake.animator.factory.create_puppet.generate_character_image", boom)
    record = generate.plan(pack_dir)
    assert record["paid"] is False
    assert record["usd"] == round(record["images"] * generate.IMAGE_USD, 3)
    monkeypatch.delenv("ANIMIND_AVATAR_SPEND_APPROVED", raising=False)
    with pytest.raises(PermissionError, match="ANIMIND_AVATAR_SPEND_APPROVED"):
        generate.generate(pack_dir, tmp_path / "paid")


def test_missing_open_eye_fails_the_eyes_gate(tmp_path):
    pack_dir = _write_pack(tmp_path / "no_open_eye", head=True, open_eye=False)
    record = settle.settle(pack_dir, tmp_path / "score", do_repair=False)
    assert not record["ready"]
    assert "eyes" in record["failedGates"]
    assert any("no white, iris or socket" in item["note"] for item in record["failed"])


def _front(tmp_path):
    pack_dir = _write_pack(tmp_path / "gates", head=True, open_eye=True)
    return pack.load(pack_dir).views["front"]


def test_head_preserved_fails_a_change_outside_the_mouth(tmp_path):
    view = _front(tmp_path)
    head = view.head_canvas.copy()
    head[50, 120] = (10, 10, 10, 255)
    changed = repair.changed(view, layers={"head": repair._head(view, head)})
    assert gates.head_preserved(view, view).passed
    failed = gates.head_preserved(changed, view)
    assert not failed.passed
    assert failed.value >= 1


def test_inpaint_artifact_fails_stripes_and_passes_an_untouched_head(tmp_path):
    view = _front(tmp_path)
    assert gates.inpaint_artifact(view, view).passed
    head = view.head_canvas.copy()
    face = view.face
    mx, my = int(face.mouth[0]), int(face.mouth[1])
    for x in range(mx - 24, mx + 24, 3):
        head[my - 8:my + 10, x] = (40, 30, 28, 255)
    striped = repair.changed(view, layers={"head": repair._head(view, head)})
    failed = gates.inpaint_artifact(striped, view)
    assert not failed.passed
    assert "stripes" in failed.note or "seam" in failed.note


def test_double_mouth_fails_a_second_painted_line(tmp_path):
    view = _front(tmp_path)
    assert gates.double_mouth(view).passed
    head = view.head_canvas.copy()
    face = view.face
    mx, my = int(face.mouth[0]), int(face.mouth[1])
    head[my - 6:my - 3, mx - 16:mx + 16] = (30, 18, 16, 255)
    head[my + 8:my + 11, mx - 16:mx + 16] = (30, 18, 16, 255)
    lined = repair.changed(view, layers={"head": repair._head(view, head)})
    failed = gates.double_mouth(lined)
    assert not failed.passed
    assert failed.value >= 2


def test_sprite_aliasing_fails_a_hard_edge_and_passes_after_resample(tmp_path):
    view = _front(tmp_path)
    failed = gates.sprite_aliasing(view)
    assert not failed.passed
    assert "hard mouth edge" in failed.note
    softened = repair.antialias_mouth(view)
    assert softened is not None
    assert gates.sprite_aliasing(softened).passed


def test_brow_present_fails_when_a_brow_layer_is_missing(tmp_path):
    view = _front(tmp_path)
    assert gates.brow_present(view).passed or view.layer("brow_left") is None
    from dataclasses import replace

    bare = replace(view, layers={key: sprite for key, sprite in view.layers.items() if not key.startswith("brow")})
    failed = gates.brow_present(bare)
    assert not failed.passed
    assert "brow_left" in failed.note


def test_pupil_inside_fails_an_iris_outside_the_socket(tmp_path):
    view = _front(tmp_path)
    iris = view.layer("iris")
    if iris is None:
        pytest.skip("synthetic pack has no iris")
    moved = repair.changed(view, layers={"iris": type(iris)(iris.image, iris.x + 80, iris.y)})
    failed = gates.pupil_inside(moved)
    assert not failed.passed
    assert "socket" in failed.note


def test_expression_files_follow_the_mouth_table_not_folder_order(tmp_path):
    import json

    from PIL import Image

    pack_dir = _write_pack(tmp_path / "named", head=True, open_eye=True)
    view_dir = pack_dir / "views" / "front"
    colours = {}
    for index, name in enumerate(contract.EXPRESSION_ORDER):
        colour = (20 + index * 20, 40, 80, 255)
        colours[name] = colour
        Image.new("RGBA", (12, 6), colour).save(view_dir / contract.expression_file(name))
    document = json.loads((view_dir / "view.json").read_text(encoding="utf-8"))
    document["expressions"] = {}
    (view_dir / "view.json").write_text(json.dumps(document), encoding="utf-8")
    loaded = pack.load_view(view_dir, "front")
    assert loaded is not None
    for name, colour in colours.items():
        assert loaded.expressions[name].image.getpixel((0, 0)) == colour


def test_emotion_semantic_fails_a_smile_labeled_sad(tmp_path):
    from PIL import Image, ImageDraw

    from products.animind_core.matrix.pack import Sprite

    view = _front(tmp_path)
    canvas = Image.new("RGBA", (80, 40), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    # Corners above the centre: a smile, stored under the sad name.
    draw.arc((8, 4, 72, 28), 20, 160, fill=(40, 20, 16, 255), width=3)
    swapped = repair.changed(view, expressions={**view.expressions, "sad": Sprite(canvas, 80, 160)})
    failed = gates.emotion_semantic(swapped)
    assert not failed.passed
    assert "expression:sad" in failed.marks
    fixed = repair.match_emotions(swapped)
    assert fixed is not None
    assert gates.shape_fault("sad", gates.mouth_shape(fixed.expressions["sad"]), "front") == ""


def test_seam_detect_fails_a_hard_step_and_passes_a_gradual_shade(tmp_path):
    view = _front(tmp_path)
    face = view.face
    assert face is not None
    head = view.head_canvas.copy()
    y = int(face.eye_line - 0.08 * face.height)
    x0 = int(face.eye_mid - 0.28 * face.height)
    x1 = int(face.eye_mid + 0.28 * face.height)
    shaded = head.copy()
    top = max(1, y - 8)
    # Slope of 3 keeps the four-row step at the seam limit and the neighbour step below it.
    for row in range(top, shaded.shape[0]):
        drop = (row - top) * 3
        shaded[row, x0:x1, :3] = np.clip(shaded[row, x0:x1, :3].astype(np.int16) - drop, 0, 255).astype(np.uint8)
    gradual = repair.changed(view, layers={"head": repair._head(view, shaded)})
    assert gates.seam_detect(gradual).passed
    hard = head.copy()
    hard[y:, x0:x1, :3] = np.clip(hard[y:, x0:x1, :3].astype(np.int16) - 36, 0, 255).astype(np.uint8)
    stepped = repair.changed(view, layers={"head": repair._head(view, hard)})
    failed = gates.seam_detect(stepped)
    assert not failed.passed
    assert "row" in failed.note


def test_seam_detect_does_not_move_the_mouth_seat(tmp_path):
    view = _front(tmp_path)
    before_mask = gates.mustache_mask(view).copy()
    gates.seam_detect(view)
    assert np.array_equal(before_mask, gates.mustache_mask(view))
    if not NEWTON.is_dir():
        return
    front = pack.load(NEWTON).views["front"]
    before = gates.face_landmarks(front)
    gates.seam_detect(front)
    after = gates.face_landmarks(front)
    assert before is not None and after is not None
    assert before["seatY"] == after["seatY"]
    assert before["seatX"] == after["seatX"]
