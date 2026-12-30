"""Solo framing keeps the head in frame, scales mouths to the face, and loads preview scenery."""
from __future__ import annotations

import numpy as np
from PIL import Image

from products.animind_core import approval, illustrated_scene, look, scene, stage_scene


def test_preview_plates_use_the_illustrated_fixture_and_never_paint(monkeypatch):
    calls = {"paint": 0}

    def paint(*_args, **_kwargs):
        calls["paint"] += 1
        raise AssertionError("preview scenery must not paint")

    monkeypatch.setattr(stage_scene, "_paint", paint)
    far, mid = stage_scene.preview_plates({"scenario": "studio", "prompt": "a library"}, template="solo", places=[0.5])
    drawn_far, drawn_mid = illustrated_scene.preview_plates("studio", "solo", [0.5])
    assert far.size == drawn_far.size and mid.size == drawn_mid.size
    assert np.asarray(far).std() > 8
    assert calls["paint"] == 0
    assert illustrated_scene.capability()["generation"] is False
    assert illustrated_scene.capability()["preview"] is True


def test_scene_loads_plates_through_stage_scenery(monkeypatch):
    seen = {}
    real = stage_scene.preview_plates

    def wrapped(body, **kwargs):
        seen["body"] = body
        seen["kwargs"] = kwargs
        return real(body, **kwargs)

    monkeypatch.setattr(stage_scene, "preview_plates", wrapped)
    lines = [{"speaker": 0, "beat": "gancho", "kind": "paraphrase", "text": "Hello.", "startMs": 0, "endMs": 2000}]
    built = scene.Scene(
        template="solo", scenario="classroom", rigs=[None], script=lines, envelope=np.ones(20),
        env_fps=10, duration_s=2.0, disclaimer="Parody", names=["Albert Einstein"], roles=["x"],
        lang="en-US", topic="a change of mind",
    )
    assert seen["body"]["scenario"] == "classroom"
    assert built.far.size[0] > look.W
    assert built.debug is False


def test_debug_overlay_stays_off_unless_the_flag_is_set(monkeypatch):
    lines = [{"speaker": 0, "beat": "gancho", "kind": "paraphrase", "text": "Hello.", "startMs": 0, "endMs": 2000}]
    kwargs = dict(
        template="solo", scenario="studio", rigs=[None], script=lines, envelope=np.ones(20),
        env_fps=10, duration_s=2.0, disclaimer="Parody", names=["Ghost"], roles=["x"], lang="en-US",
    )
    monkeypatch.delenv("ANIMIND_SCENE_DEBUG", raising=False)
    clean = np.asarray(scene.Scene(**kwargs).frame(0.8).convert("RGB"))
    red = (clean[:, :, 0] > 220) & (clean[:, :, 1] < 40) & (clean[:, :, 2] < 40)
    assert int(red.sum()) < 40
    monkeypatch.setenv("ANIMIND_SCENE_DEBUG", "1")
    marked = np.asarray(scene.Scene(**kwargs).frame(0.8).convert("RGB"))
    red = (marked[:, :, 0] > 220) & (marked[:, :, 1] < 40) & (marked[:, :, 2] < 40)
    green = (marked[:, :, 1] > 220) & (marked[:, :, 0] < 40) & (marked[:, :, 2] < 40)
    assert int(red.sum() + green.sum()) >= 40


def test_einstein_head_ink_is_narrower_than_the_canvas_and_stays_in_frame(tmp_path):
    skin = approval.build_einstein(tmp_path / "einstein")
    built, _track = approval.monologue(skin, name="Albert Einstein", scenario="studio")
    front = built.rigs[0]["front"]
    assert front.head_ink is not None
    assert front.face_w < front.size[0] * 0.8
    frame = built.frame(3.2)
    head = built.trace[-1]["faces"][0]["head"]
    assert head[0] >= 2 and head[1] >= 2
    assert head[2] <= built.OW - 2 and head[3] <= built.OH - 2
    mouth = built.trace[-1]["mouths"][0]["box"]
    assert mouth[2] - mouth[0] < front.face_w * 0.45
    rgb = np.asarray(frame.convert("RGB"))
    assert frameqa_clean(rgb, built.trace[-1], (built.OW, built.OH))


def frameqa_clean(rgb, trace_frame, size):
    from products.animind_core import frameqa

    return frameqa.picture_faults(rgb, trace_frame, size) == []


def test_transparent_border_still_keys_a_black_stage_card():
    """A warp can clear the border and leave the black card opaque inside it."""
    card = Image.new("RGBA", (80, 100), (0, 0, 0, 255))
    card.paste((214, 170, 140, 255), (22, 28, 58, 78))
    px = card.load()
    for x in range(80):
        px[x, 0] = (0, 0, 0, 0)
        px[x, 99] = (0, 0, 0, 0)
    for y in range(100):
        px[0, y] = (0, 0, 0, 0)
        px[79, y] = (0, 0, 0, 0)
    keyed = scene._open_stage_edge(card)
    from products.animind_core import dock

    keyed = dock.key_backdrop(keyed)
    assert keyed.getpixel((2, 2))[3] == 0
    assert keyed.getpixel((40, 50))[3] == 255


def test_keep_head_in_frame_pulls_back_a_shot_that_would_cut_the_hair():
    head = Image.new("RGBA", (200, 260), (0, 0, 0, 0))
    head.paste((220, 180, 150, 255), (20, 10, 180, 240))
    rig = scene.RigView(
        size=(200, 400),
        layers=[("head", head, (0, 0), 2)],
        visemes={},
        head_ink=(20, 10, 180, 240),
        face_w=160,
    )
    views = {"front": rig, "left": rig, "right": rig}
    lines = [{"speaker": 0, "kind": "quote", "text": "Stay.", "beat": "tese", "startMs": 0, "endMs": 3000}]
    built = scene.Scene(
        template="solo", scenario="studio", rigs=[views], script=lines,
        envelope=np.ones(20), env_fps=10, duration_s=3.0, disclaimer="Parody",
        names=["Albert Einstein"], roles=["x"], lang="en-US",
    )
    tight = look.Shot(scene.W / 2, 40.0, 2.1, "cu")
    kept = built._keep_head_in_frame(tight, 0)
    box = built._head_frame_box(0)
    assert box is not None
    z = look.clamp_shot(kept).zoom * (1 + scene.PUSH_CU)
    top = kept.cy - (scene.H / 2) / z
    assert box[1] - 8 >= top or kept.zoom < tight.zoom
