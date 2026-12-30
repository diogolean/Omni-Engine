"""Locks for what the renders had lost: brows on the brow, a head that ignores the voice, mouths where they were filed."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from products.animind_core import scene

SCALE = 0.4
CANVAS = (1080, 1920)
EYE_Y = 640


def _sprite(size: tuple[int, int], fill: tuple[int, int, int]) -> Image.Image:
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(image).ellipse((0, 0, size[0] - 1, size[1] - 1), fill=(*fill, 255))
    return image


def _layer(image: Image.Image, xy: tuple[int, int], name: str, z: int) -> tuple:
    small = image.resize((round(image.width * SCALE), round(image.height * SCALE)))
    return name, small, (round(xy[0] * SCALE), round(xy[1] * SCALE)), z


def human_rig() -> scene.RigView:
    """A cut-out person with sprite brows and no stroke model, the way the approved packs are filed."""
    rv = scene.RigView(size=(round(CANVAS[0] * SCALE), round(CANVAS[1] * SCALE)), human_mouth=True, px_scale=SCALE)
    rv.layers = [
        _layer(_sprite((900, 1100), (40, 40, 44)), (90, 800), "torso", 0),
        _layer(_sprite((500, 600), (226, 180, 150)), (290, 320), "head", 2),
        _layer(_sprite((90, 30), (90, 84, 78)), (400, 590), "brow_left", 8),
        _layer(_sprite((90, 30), (90, 84, 78)), (590, 590), "brow_right", 8),
    ]
    for code in "XABCDEFGH":
        tall = 14 if code in "XA" else 50
        _n, image, xy, z = _layer(_sprite((80, tall), (40, 16, 18)), (500, 780), code, 10)
        rv.visemes[code] = (image, xy, z)
    rv.human_eyes = {
        "forehead": [380, 540, 700, 630], "browHeight": 30, "iris": [450, EYE_Y, 8], "shift": [4, 3],
        "sclera": [420, 630, 660, 652], "lines": {"open": 632, "half": 640, "closed": 650},
        "painted": {"open": 632, "half": 640, "closed": 650}, "browBottom": 620, "eyeTop": 630,
    }
    head = next(part for part in rv.layers if part[0] == "head")
    rv.head_ink = (*head[2], head[2][0] + head[1].width, head[2][1] + head[1].height)
    rv.face_w = head[1].width
    return rv


def _scene(rv: scene.RigView, emotion: str = "neutro") -> scene.Scene:
    return scene.Scene(
        template="solo", scenario="studio", rigs=[{"front": rv}],
        script=[{"speaker": 0, "text": "One.", "startMs": 0, "endMs": 5000, "emotion": emotion, "view": "front",
                 "visemes": [{"t": 0.0, "v": "B"}]}],
        envelope=np.zeros(500), env_fps=100, duration_s=5.0, disclaimer="", names=["Ada"], roles=[""], lang="en-US",
    )


def _paint(built: scene.Scene, viseme: str, amp: float = 0.0, t: float = 2.6) -> tuple[np.ndarray, tuple[float, float]]:
    stage = Image.new("RGBA", (round(scene.W * scene.SS), round(scene.H * scene.SS)), (0, 0, 0, 0))
    built._mouth_log, built._face_log = [], []
    built._draw_char(stage, 0, t, amp, (viseme, "X", 1.0), speaking=True)
    puppet = built._face_log[0]["puppet"]
    return np.asarray(stage).astype(int), (puppet["x"], puppet["y"])


def _centre(changed: np.ndarray, origin: tuple[float, float]) -> tuple[float, float]:
    ys, xs = np.nonzero(changed)
    assert xs.size, "nothing was drawn"
    return (xs.mean() - origin[0]) / SCALE, (ys.mean() - origin[1]) / SCALE


@pytest.mark.parametrize("emotion", ["neutro", "alegre", "irritado", "surpreso"])
def test_sprite_brows_stay_on_the_forehead(emotion):
    # The forehead box is in canvas pixels and the sprite in stage pixels. Mixing them dropped
    # both brows onto the chest, which read as "no eyebrows" plus a stray prop by the lectern.
    whole = human_rig()
    bare = human_rig()
    bare.layers = [part for part in bare.layers if not part[0].startswith("brow")]
    with_brows, origin = _paint(_scene(whole, emotion), "X")
    without, _ = _paint(_scene(bare, emotion), "X")
    x, y = _centre(np.abs(with_brows - without).max(axis=2) > 25, origin)
    assert abs(x - 540) < 12
    assert 560 < y < EYE_Y - 15


def test_the_voice_does_not_move_the_head():
    rv = human_rig()
    rv.visemes = {code: rv.visemes["X"] for code in rv.visemes}
    built = _scene(rv)
    quiet, _ = _paint(built, "B", amp=0.0)
    loud, _ = _paint(built, "B", amp=1.0)
    assert np.array_equal(quiet, loud)


def _filed_mouth(ink_top: int, tall: int) -> Image.Image:
    """One viseme in the shared mouth box. The ink sits where the pack filed it, not on the rest lip."""
    image = Image.new("RGBA", (80, 70), (0, 0, 0, 0))
    ImageDraw.Draw(image).ellipse((8, ink_top, 71, ink_top + tall - 1), fill=(40, 16, 18, 255))
    return image


def test_an_open_human_mouth_stays_where_it_was_filed():
    # A human set shares one box. An open mouth reaches higher in that box than the closed lip.
    # Sliding it down until the upper lips meet is the hop the approved packs never had.
    filed = {"X": 30, "B": 18, "D": 16}
    tall = {"X": 12, "B": 36, "D": 42}
    rv = human_rig()
    for code, top in filed.items():
        rv.visemes[code] = _layer(_filed_mouth(top, tall[code]), (500, 780), code, 10)[1:]
    rows = {}
    for viseme, top in filed.items():
        painted, origin = _paint(_scene(rv), viseme)
        ink = (painted[..., :3].max(axis=2) < 45) & (painted[..., 0] > painted[..., 1] + 12) & (painted[..., 3] > 128)
        rows[viseme] = (np.flatnonzero(ink.any(axis=1))[0] - origin[1]) / SCALE
    # Breath and the stage resize move every mouth together. The filed gap is what must survive.
    assert abs((rows["X"] - rows["D"]) - (filed["X"] - filed["D"])) < 4
    assert abs((rows["X"] - rows["B"]) - (filed["X"] - filed["B"])) < 4
    assert rows["D"] < rows["X"] - 8
