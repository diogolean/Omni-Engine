"""The matrix runner scores a folder and writes the web-shaped record. Packs stay outside git."""
from pathlib import Path

import pytest

from products.animind_core.matrix import contract, settle

HANDOFF = Path("/tmp/w")
EINSTEIN = HANDOFF / "einstein_puppets_p26" / "assets" / "puppets" / "albert_einstein"
NEWTON = HANDOFF / "newton_puppets_p26" / "assets" / "puppets" / "isaac_newton"
PLATE = HANDOFF / "plate" / "albert_einstein_ca8386e2"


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
        },
    }
    assert contract.problems(record) == []


@pytest.mark.skipif(not EINSTEIN.is_dir(), reason="validated Einstein pack is not in this checkout")
def test_validated_einstein_passes_as_filed(tmp_path):
    record = settle.settle(EINSTEIN, tmp_path, do_repair=False)
    assert record["ready"], record["failed"]
    assert (tmp_path / "matrix_sheet.png").is_file()


@pytest.mark.skipif(not NEWTON.is_dir(), reason="validated Newton pack is not in this checkout")
def test_newton_passes_after_offline_repair(tmp_path):
    filed = settle.settle(NEWTON, tmp_path / "filed", do_repair=False)
    assert not filed["ready"]
    repaired = settle.settle(NEWTON, tmp_path / "repaired", do_repair=True)
    assert repaired["ready"], repaired["failed"]


@pytest.mark.skipif(not PLATE.is_dir(), reason="refused plate is not in this checkout")
def test_refused_plate_is_not_a_front(tmp_path):
    record = settle.settle(PLATE, tmp_path, do_repair=False)
    assert not record["ready"]
    assert "true_front" in record["failedGates"]
