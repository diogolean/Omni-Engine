"""A stored puppet is recovered from its transparent original, not from a board."""
from __future__ import annotations

import json

from fastapi.testclient import TestClient
from PIL import Image

H = {"Authorization": "Bearer test-key"}


def test_opaque_board_does_not_count_as_the_original(tmp_path, monkeypatch):
    monkeypatch.setenv("CORE_API_KEY", "test-key")
    monkeypatch.setenv("ANIMIND_DATA_DIR", str(tmp_path))
    root = tmp_path / "assets" / "puppets"
    real = root / "ada_real"
    (real / "views" / "front").mkdir(parents=True)
    (real / "views" / "left").mkdir()
    (real / "views" / "right").mkdir()
    for name in ("front", "left", "right"):
        (real / "views" / name / "view.json").write_text("{}", encoding="utf-8")
    (real / "rig.json").write_text("{}", encoding="utf-8")
    (real / "character.json").write_text(json.dumps({"id": "ada_real", "artStyle": "cartoon"}), encoding="utf-8")
    original = Image.new("RGBA", (32, 48), (0, 0, 0, 0))
    original.putpixel((1, 1), (10, 20, 30, 255))
    original.save(real / "source_original.png")
    board = root / "board_only"
    board.mkdir()
    (board / "rig.json").write_text("{}", encoding="utf-8")
    Image.new("RGB", (480, 620), (0, 0, 0)).save(board / "views_contact_sheet.png")
    from products.animind_core.app import app

    client = TestClient(app)
    hidden = client.get("/v1/puppets", headers=H)
    assert hidden.status_code == 404
    assert hidden.json() == {"detail": "not found"}
    listed = client.get("/v1/puppets", headers={**H, "X-Animind-User": "user_one"})
    assert listed.status_code == 200, listed.text
    body = listed.json()
    by_id = {row["id"]: row for row in body["puppets"]}
    assert by_id["ada_real"]["sourceOriginal"] == {"present": True, "transparent": True}
    assert by_id["ada_real"]["artStyle"] == "cartoon"
    assert by_id["ada_real"]["ready"] is True
    assert by_id["board_only"]["contactSheet"]["size"] == [480, 620]
    assert by_id["board_only"]["contactSheet"]["provesOriginal"] is False
    assert by_id["board_only"]["sourceOriginal"]["present"] is False
    assert by_id["board_only"]["ready"] is False
    assert any(row["path"].endswith("/albert_einstein") and row["exists"] is False for row in body["searched"])
    assert not any("ca8386e2" in row["path"] for row in body["searched"])
    assert body["scenario"] == {"embedded": False, "control": "shared", "states": ["on", "off"]}
    imported = tmp_path / "import" / "deepseek_cyborg_v3"
    (imported / "views" / "front").mkdir(parents=True)
    (imported / "views" / "left").mkdir()
    (imported / "views" / "right").mkdir()
    for name in ("front", "left", "right"):
        (imported / "views" / name / "view.json").write_text("{}", encoding="utf-8")
    (imported / "character.json").write_text(json.dumps({"id": "deepseek_cyborg_v3", "mouthProfile": "robot_capsule"}), encoding="utf-8")
    (imported / "matrix.json").write_text(json.dumps({"schema": "animind.matrix.v1", "ready": True, "mouthProfile": "robot_capsule"}), encoding="utf-8")
    monkeypatch.setenv("ANIMIND_PUPPETS_DIR", str(tmp_path / "import"))
    catalogued = client.get("/v1/puppets", headers={**H, "X-Animind-User": "user_one"})
    robot = {item["id"]: item for item in catalogued.json()["puppets"]}["deepseek_cyborg_v3"]
    assert robot["matrix"] is True
    assert robot["matrixReady"] is True
    assert robot["mouthProfile"] == "robot_capsule"
    assert robot["views"] == {"front": True, "left": True, "right": True}
    assert robot["ready"] is False
    charge = tmp_path / "recovered" / "einstein_v1"
    charge.mkdir(parents=True)
    head = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    head.putpixel((2, 2), (20, 30, 40, 255))
    head.save(charge / "head_front.png")
    (charge / "manifest.json").write_text(json.dumps({
        "id": "einstein_v1",
        "family": "charge",
        "artStyle": "charge",
        "body": "absent",
        "profile": "head-only",
        "ready": False,
        "missing": ["raw plates", "eyes", "mouths", "body"],
        "heads": ["head_front.png"],
        "views": {"front": True, "3q_left": False, "3q_right": False},
    }), encoding="utf-8")
    again = client.get("/v1/puppets", headers={**H, "X-Animind-User": "user_one"})
    row = {item["id"]: item for item in again.json()["puppets"]}["einstein_v1"]
    assert row["family"] == "charge"
    assert row["body"] == "absent"
    assert row["heads"][0]["role"] == "head"
    assert row["heads"][0]["transparent"] is True
    assert "raw plates" in row["missing"]
