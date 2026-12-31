"""``animind.matrix.v1``: what every puppet has, whatever its skin.

Distances are shares of ``F``, the eye-line-to-chin height of the view. ``F`` does not change
when the head turns, so one number holds for a front, a three-quarter and a 2K caricature.

A brow pose is written by what the viewer sees, not by a rotation sign:
``raise_`` lifts the brow, ``inner_drop`` turns its inner end down (a frown) in degrees.
A negative ``inner_drop`` lifts the inner end (a sad or worried brow).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA = "animind.matrix.v1"
VERSION = 1

# On-disk factory names. Matrix row ids are the public names of those views.
REQUIRED_VIEWS = ("front", "left", "right", "profile")
OPTIONAL_VIEWS = ()
VIEWS = REQUIRED_VIEWS + OPTIONAL_VIEWS
# Screen direction a view looks to. The mouth sits on that side of the face.
LOOK = {"front": 0, "left": -1, "right": 1, "profile": -1}
# Same rows as MATRIX_VIEWS. ``left`` and ``right`` are the three-quarter views.
MATRIX_VIEWS = ("front", "three_quarter_left", "three_quarter_right", "profile")
WEB_VIEW = {"front": "front", "left": "three_quarter_left", "right": "three_quarter_right", "profile": "profile"}
PACK_VIEW = {web: pack for pack, web in WEB_VIEW.items()}

VISEMES = ("X", "A", "B", "C", "D", "E", "F", "G", "H")
SMILE = "smile"
MOUTHS = VISEMES + (SMILE,)
MATRIX_MOUTHS = MOUTHS
LIDS = ("open", "half", "closed")
MATRIX_EYES = ("open", "half", "closed", "gaze_left", "gaze_right", "gaze_camera")
MATRIX_BROWS = ("neutral", "raised_max", "frown")
GAZE = {"center": (0.0, 0.0), "left": (-1.0, 0.0), "right": (1.0, 0.0), "up": (0.0, -1.0), "down": (0.0, 1.0)}
# Web gaze columns map onto the contract gaze names.
MATRIX_GAZE = {"gaze_left": "left", "gaze_right": "right", "gaze_camera": "center"}

HEAD_LAYERS = ("torso", "head")
TRACKING_EYE_LAYERS = ("eye_white", "iris", "eye_socket")
LID_LAYERS = ("eyes_half", "eyes_closed")
BROW_LAYERS = ("brow_left", "brow_right")

# At this lid travel the open eye is drawn with the half lid.
SQUINT_AT = 0.20


@dataclass(frozen=True)
class Brow:
    raise_: float = 0.0
    inner_drop: float = 0.0


@dataclass(frozen=True)
class Recipe:
    """One expression. ``mouth`` is the resting sprite; speech swaps it for a viseme."""

    left: Brow
    right: Brow
    lid: float
    gaze: tuple[float, float]
    mouth: str
    stroke: str
    stroke_weight: float = 1.0

    @property
    def lids(self) -> str:
        return "half" if self.lid >= SQUINT_AT else "open"


def _both(raise_: float, inner_drop: float) -> dict[str, Brow]:
    return {"left": Brow(raise_, inner_drop), "right": Brow(raise_, inner_drop)}


# Emotion-sheet names, in the order every character uses.
EXPRESSION_ORDER = (
    "neutral", "happy", "smug_smile", "ironic", "angry", "stressed_grimace", "sad", "surprised", "thoughtful",
)

# ``stroke`` names the vector state in ``brow_draw`` for packs that store a brow model.
EXPRESSIONS: dict[str, Recipe] = {
    "neutral": Recipe(**_both(0.0, 0.0), lid=0.0, gaze=(0.0, 0.0), mouth="neutral", stroke="neutral"),
    "happy": Recipe(**_both(0.035, -3.0), lid=0.0, gaze=(0.0, -0.4), mouth="happy", stroke="happy"),
    "smug_smile": Recipe(**_both(0.015, -2.0), lid=0.0, gaze=(0.0, 0.0), mouth="smug_smile", stroke="happy", stroke_weight=0.5),
    "ironic": Recipe(left=Brow(0.05, -4.0), right=Brow(-0.01, 5.0), lid=0.32, gaze=(0.45, -0.2), mouth="ironic", stroke="mocking"),
    "angry": Recipe(**_both(-0.02, 13.0), lid=0.40, gaze=(0.25, 0.45), mouth="angry", stroke="angry"),
    "stressed_grimace": Recipe(**_both(0.01, -7.0), lid=0.0, gaze=(0.0, 0.0), mouth="stressed_grimace", stroke="sad", stroke_weight=0.6),
    "sad": Recipe(**_both(0.005, -12.0), lid=0.22, gaze=(0.0, 0.8), mouth="sad", stroke="sad"),
    "surprised": Recipe(**_both(0.07, -1.0), lid=0.0, gaze=(0.0, -0.4), mouth="surprised", stroke="surprised"),
    "thoughtful": Recipe(left=Brow(0.04, -4.0), right=Brow(0.005, 3.0), lid=0.18, gaze=(-0.25, -0.35), mouth="thoughtful", stroke="thoughtful"),
}

# Brow columns. ``raised_max`` is the contract limit; ``frown`` is the angry recipe.
BROW_POSES: dict[str, Brow] = {
    "neutral": Brow(0.0, 0.0),
    "raised_max": Brow(0.08, -1.0),
    "frown": Brow(-0.02, 13.0),
}

@dataclass(frozen=True)
class MouthShape:
    """Expected mouth of one expression. Curve is corners against the centre.

    ``down`` means the corners sit below the centre (a frown). ``up`` means they
    sit above the centre (a smile). ``flat`` is a straight line. ``crooked`` is a
    slight tilt, not a smile and not a frown.
    """

    curve: str
    opening: str
    teeth: str


# One table for every character. File names map through this table, never by file order.
MOUTH_SHAPES: dict[str, MouthShape] = {
    "neutral": MouthShape("flat", "closed", "none"),
    "happy": MouthShape("up", "open", "show"),
    "smug_smile": MouthShape("up", "any", "any"),
    "ironic": MouthShape("up", "any", "any"),
    "angry": MouthShape("any", "any", "clenched"),
    "stressed_grimace": MouthShape("any", "any", "clenched"),
    "sad": MouthShape("down", "closed", "none"),
    "surprised": MouthShape("any", "round", "none"),
    "thoughtful": MouthShape("crooked", "closed", "none"),
}


def expression_file(name: str) -> str:
    """Sprite file for a contract expression. The table decides the name, not the folder order."""
    key = str(name or "").strip().lower()
    canon = key if key in MOUTH_SHAPES else ALIASES.get(key, "")
    if canon not in MOUTH_SHAPES:
        raise KeyError(name)
    return f"expressions/{canon}.png"


# Names the script writer and older callers use.
ALIASES = {
    "neutro": "neutral", "alegre": "happy", "sorriso": "smug_smile", "smile": "smug_smile",
    "ironico": "ironic", "irônico": "ironic", "desdenhoso": "ironic", "sceptical": "ironic", "skeptical": "ironic",
    "irritado": "angry", "bravo": "angry", "tenso": "stressed_grimace", "tense": "stressed_grimace",
    "triste": "sad", "surpreso": "surprised", "pensativo": "thoughtful", "thinking": "thoughtful",
}


def expression(name: str) -> Recipe:
    """The recipe for a contract name or a script emotion. Unknown names rest at neutral."""
    key = str(name or "").strip().lower()
    return EXPRESSIONS[key if key in EXPRESSIONS else ALIASES.get(key, "neutral")]


def pack_view(name: str) -> str:
    """Factory view name for a web row id or a factory name."""
    key = str(name or "").strip()
    return PACK_VIEW.get(key, key if key in VIEWS else key)


def web_view(name: str) -> str:
    """Web row id for a factory view name."""
    return WEB_VIEW.get(str(name or "").strip(), str(name or "").strip())


def columns() -> list[dict[str, str]]:
    """The fixed columns: mouths, eyes, brows, emotion-sheet expressions."""
    return [
        *({"id": f"mouth:{name}", "group": "mouth", "label": name} for name in MATRIX_MOUTHS),
        *({"id": f"eyes:{name}", "group": "eyes", "label": name} for name in MATRIX_EYES),
        *({"id": f"brows:{name}", "group": "brows", "label": name} for name in MATRIX_BROWS),
        *({"id": f"expression:{name}", "group": "expression", "label": name} for name in EXPRESSION_ORDER),
    ]


def engine_brow_pose(name: str, face_px: float) -> tuple[float, float, float, float]:
    """``(left dy, right dy, left turn, right turn)`` for ``human_eyes.pose_brow``.

    That function turns with ``PIL.Image.rotate``: positive is counter-clockwise, which lifts the
    inner end of the screen-left brow. A frown is therefore negative on the left, positive on the right.
    """
    recipe = expression(name)
    return (
        -recipe.left.raise_ * face_px, -recipe.right.raise_ * face_px,
        -recipe.left.inner_drop, recipe.right.inner_drop,
    )


@dataclass(frozen=True)
class Limits:
    """Gate limits. Measured on the approved ``albert_einstein`` family, with room for other faces."""

    # Drawn mouth height, share of F.
    mouth_open: dict[str, float] = field(default_factory=lambda: {
        "X": 0.06, "A": 0.08, "B": 0.16, "G": 0.16, "H": 0.17, "C": 0.16, "F": 0.19, "E": 0.20, "D": 0.24, "rest": 0.24,
    })
    mouth_width: float = 0.42
    # A viseme thinner than this is a line, not a mouth. Einstein's closed mouths are about 0.034 F.
    mouth_min_height: float = 0.015
    mouth_min_px: int = 2
    # The widest vowel must visibly open over the rest mouth.
    mouth_range: float = 0.06
    # Mouth centre between the eye line (0) and the chin (1).
    mouth_along: tuple[float, float] = (0.54, 0.80)
    # Mouth centre from the eye midpoint, share of F.
    mouth_front_offset: float = 0.09
    # Three-quarter mouths sit on the nose-to-chin line of that view. Share of F.
    mouth_midline: float = 0.03
    # Mouth centre within this share of the face width of the nose-tip seat.
    mouth_anchor: float = 0.03
    # Mouth centre, share of the nose-tip to chin-tip span.
    mouth_nose_chin: float = 0.375
    # Every drawn mouth pixel stays on the skin. A share above this is outside.
    mouth_outside: float = 0.0
    # Front and three-quarter mouths keep this margin to the skin edge, share of F.
    mouth_edge: float = 0.04
    # Lab distance from the same front mouth. Flat black and a missing tooth row also fail.
    mouth_palette: float = 14.0
    # Mouth skin lighter than the cheek ring, in Lab L. A pale inpaint halo fails above this.
    mouth_halo: float = 8.0
    # Share of chin-contour steps that stay flat and then jump by 2px or more.
    # The approved Einstein three-quarter jaw sits at 0.093.
    jaw_stair: float = 0.10
    # Share of mouth ink that reads as lip. A flat fill or a mouth with no lip colour fails below this.
    mouth_lip: float = 0.04
    # Kept for the contract document. A thin mouth fails mouth_lip when the stroke breaks apart.
    mouth_jagged: float = 0.55
    # Changed head pixels whose gradient stays in one direction. A stretched inpaint fails above this.
    inpaint_stripe: float = 0.82
    # Mean gradient on one changed row or column. A hard horizontal or vertical seam fails above this.
    inpaint_seam: float = 48.0
    # Share of a mouth contour that jumps from clear to opaque with no partial alpha.
    sprite_alias: float = 0.35
    # Straight luminance step along a face row or column. A pasted plate edge fails above this.
    seam_step: float = 12.0
    # The same step measured across two rows. A brow shade spreads out; a pasted edge does not.
    seam_short: float = 8.0
    # Share of the face height a straight step must cover before it counts as a seam.
    seam_span: float = 0.18
    # Mouth-skin sharpness over cheek sharpness. A blurred fill falls below this.
    blur_ratio: float = 0.42
    ghost_ink: float = 0.012
    ghost_smear: float = 0.08
    brow_raise: float = 0.09
    brow_eye_overlap: float = 0.04
    brow_flat_edge: float = 0.45
    brow_residue: float = 0.10
    brow_scar: float = 25.0
    iris_outside: float = 0.25
    lid_uncovered: float = 0.06
    half_cover: tuple[float, float] = (0.20, 0.92)
    front_skew: float = 0.10
    front_eye_ratio: float = 0.80
    mirrored_half: float = 2.0
    scale_drift: float = 0.15
    eye_line_drift: float = 0.015
    # The approved Einstein front sits 6.8 from its turned views. The reference pack must pass as filed.
    skin_delta_e: float = 8.0
    halo: float = 0.03
    opaque_frame: float = 0.02


LIMITS = Limits()

GATES = (
    "completeness", "views_complete", "anchors", "mouth_anchor", "mouth_inside", "mouth_halo", "mouth_lip", "mouth_style", "jaw_edge", "single_mouth", "mouth_open", "mouth_range", "erased_mouth",
    "brows", "eyes", "true_front", "scale", "skin", "cutout", "side_mouths", "body",
    "inpaint_artifact", "head_preserved", "double_mouth", "sprite_aliasing",
    "seam_detect", "blur_patch", "emotion_semantic",
)


def document() -> dict[str, Any]:
    """The contract as plain data, for clients that do not import Python."""
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "unit": "F = eye line to chin of the view",
        "views": {
            "required": list(REQUIRED_VIEWS), "optional": list(OPTIONAL_VIEWS), "look": dict(LOOK),
            "matrix": list(MATRIX_VIEWS), "web": dict(WEB_VIEW),
        },
        "layers": {
            "base": [*HEAD_LAYERS, "neck (own layer, or part of the torso)"],
            "eyes": {"tracking": list(TRACKING_EYE_LAYERS), "lids": list(LID_LAYERS), "robots": "eyes_track=false: no white, iris or socket layer"},
            "brows": list(BROW_LAYERS),
            "front_of_mouth": ["mustache (optional)"],
        },
        "mouths": {"visemes": list(VISEMES), "smile": SMILE, "matrix": list(MATRIX_MOUTHS), "anchor": "one canvas and one anchor for the nine visemes"},
        "lids": list(LIDS),
        "eyes": list(MATRIX_EYES),
        "brows": {"matrix": list(MATRIX_BROWS), "poses": {name: asdict(pose) for name, pose in BROW_POSES.items()}},
        "gaze": {name: list(value) for name, value in GAZE.items()},
        "columns": columns(),
        "expressions": {name: {**asdict(recipe), "lids": recipe.lids} for name, recipe in EXPRESSIONS.items()},
        "expressionOrder": list(EXPRESSION_ORDER),
        "mouthShapes": {name: asdict(shape) for name, shape in MOUTH_SHAPES.items()},
        "aliases": dict(ALIASES),
        "limits": asdict(LIMITS),
        "gates": list(GATES),
    }


def problems(record: Any) -> list[str]:
    """Why ``matrix.json`` is not a valid record of this contract. Empty when it is."""
    if not isinstance(record, dict):
        return ["not an object"]
    found = []
    if record.get("schema") != SCHEMA or record.get("version") != VERSION:
        found.append(f"schema is not {SCHEMA} version {VERSION}")
    if not isinstance(record.get("eyesTrack"), bool):
        found.append("eyesTrack is not a boolean")
    views = record.get("views")
    if not isinstance(views, dict):
        return [*found, "views is not an object"]
    present = {pack_view(name) for name in views}
    needed = REQUIRED_VIEWS
    if record.get("profileOptional"):
        needed = tuple(name for name in REQUIRED_VIEWS if name != "profile")
    for name in needed:
        if name not in present:
            found.append(f"view {name} is missing")
    for name, view in views.items():
        if pack_view(name) not in VIEWS:
            found.append(f"view {name} is not in the contract")
            continue
        for key in ("eyeLine", "chin", "face", "mouth", "eyes"):
            if not isinstance(view, dict) or key not in view:
                found.append(f"view {name} has no {key}")
    if record.get("ready") and (record.get("failed") or found):
        found.append("ready with failed gates")
    return found
