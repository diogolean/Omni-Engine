"""Exercise the one-click assembly and PIL renderer without providers or encoding."""
import json
import socket
from itertools import groupby

import pytest
from PIL import Image

from products.animind_core import eyes, frameqa, mouth_anchor, mouthset, rig, scene, script, sheet
from products.animind_core.generate_avatar import generate_avatar

VIEWS = ("front", "left", "right")
VISEMES = "XABCDEFGH"
RESTS = {
    "neutro": "neutral", "alegre": "happy", "irritado": "angry", "bravo": "angry",
    "surpreso": "surprised", "triste": "sad", "desdenhoso": "ironic", "ironico": "ironic",
    "pensativo": "thoughtful",
}


@pytest.fixture(scope="module")
def puppet(tmp_path_factory):
    data = tmp_path_factory.mktemp("oneclick")

    def offline(*args, **kwargs):
        pytest.fail("One-click fixture must not request generated shots or open a connection")

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ANIMIND_DATA_DIR", str(data))
        patch.setenv("ANIMIND_DRY_RUN", "1")
        patch.delenv("ANIMIND_MOUTHS", raising=False)  # exercise the one-click default
        patch.setattr(rig, "generate_shots", offline)
        patch.setattr(socket.socket, "connect", offline)
        result = generate_avatar({"name": "Test puppet", "dryRun": True}, "test_owner", "")
        assert result["generator"] == "mock"
        yield result, data / "users" / "test_owner" / "puppets" / result["id"]


@pytest.mark.parametrize("name", VIEWS)
def test_view_has_renderable_layers_and_blinks(puppet, name):
    result, skin = puppet
    public = result["views"][name]
    assert result["alignment"][name]["pass"]
    layer_names = {layer["name"] for layer in public["layers"]}
    assert {
        "torso", "neck", "head", "brows", "eyes", "eye_white", "iris", "eye_socket",
        "eyes_half", "eyes_closed",
    } <= layer_names
    assert set(public["visemes"]) == set(VISEMES)
    assert set(RESTS.values()) <= public["expressions"].keys()

    # Check the saved art too: load_view alone can silently fall back to left for front.
    placement = mouth_anchor.judge_view(skin / "views" / name, name)
    assert placement["pass"], placement
    view = rig.load_view(skin, name)
    assert {layer["name"] for layer in view["layers"]} == layer_names
    assert {v: layer["name"] for v, layer in view["visemes"].items()} == {
        v: f"mouth_{v}" for v in VISEMES
    }
    assert view["expressions"].keys() == public["expressions"].keys()
    for layer in [*view["layers"], *view["visemes"].values(), *view["expressions"].values()]:
        with Image.open(layer["url"]) as sprite:
            assert sprite.size == (layer["w"], layer["h"])
            assert sprite.getchannel("A").getbbox(), layer["name"]
    with Image.open(view["expressions"]["happy"]["url"]) as smile:
        assert not mouthset.lacks_teeth(smile)
        assert frameqa.happy_cavity(smile) >= frameqa.HAPPY_REST_FLOOR

    cycle = [state for state, _ in groupby(eyes.blink(i / 60, seed=7) for i in range(180))]
    assert cycle[:5] == ["open", "half", "closed", "half", "open"]
    frames = [sheet.compose(view, lids=state) for state in cycle[:3]]
    for eye_box in view["mouthQA"]["eyes"]:
        assert len({frame.crop(eye_box).tobytes() for frame in frames}) == 3


def test_scene_uses_each_viseme_and_switches_to_the_emotional_rest(puppet):
    result, skin = puppet
    contract = result["expressionContract"]
    assert set(contract["visemes"]) == set(VISEMES)
    assert set(contract["lids"]) == {"open", "half", "closed"}
    assert set(script.EMOTIONS) == set(contract["emotions"]) == set(RESTS)
    assert {emotion: contract["mouth"][emotion] for emotion in RESTS} == RESTS
    assert RESTS.keys() <= contract["brows"].keys()
    views = {}
    for name in VIEWS:
        view = rig.load_view(skin, name)
        views[name] = scene.load_rig_view(view, scene.fit_scale(view["canvas"]["h"], "solo", 0))
    lines = [
        {"speaker": 0, "text": "Test.", "emotion": emotion, "view": VIEWS[i % len(VIEWS)],
         "startMs": i * 1000, "endMs": i * 1000 + 800, "visemes": [{"t": i, "v": code}]}
        for i, (emotion, code) in enumerate(zip(RESTS, VISEMES, strict=True))
    ]
    show = scene.Scene(template="solo", scenario="studio", rigs=[views], script=lines,
                       envelope=[], env_fps=100, duration_s=10, disclaimer="", names=["Test"])
    for i, line in enumerate(lines):
        show.frame(i + 0.5)
        trace = show.trace[-1]
        assert trace["faces"][0]["emotion"] == line["emotion"]
        (mouth,) = trace["mouths"]
        assert (mouth["view"], mouth["v"], mouth["layers"]) == (line["view"], VISEMES[i], 1)
        show.frame(i + 0.9)  # silent beat while the line's expression is still active
        (rest,) = show.trace[-1]["mouths"]
        assert (rest["v"], rest["layers"]) == (f"X_{RESTS[line['emotion']]}", 1)


def test_independent_right_shot_faces_right(puppet, tmp_path):
    # Paid builds can replace the mirrored view. Replay that cut on the mock master.
    _, skin = puppet
    boxes = json.loads((skin / "rig.json").read_text(encoding="utf-8"))["boxes"]
    rig.assemble(tmp_path, {"closed": skin / "character.png"}, boxes, str,
                 matte=lambda image: image.convert("RGBA"), view_name="right")
    placement = mouth_anchor.judge_view(tmp_path / "views" / "right", "right")
    assert placement["pass"], placement
