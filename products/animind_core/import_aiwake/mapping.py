"""Explicit Aiwake-to-matrix names. Files are chosen by these names, never by folder order."""
from __future__ import annotations

from products.animind_core.matrix import contract

# Aiwake view folders -> CORE pack views. Profile is not authored in Aiwake.
VIEW_MAP = {
    "facing_front": "front",
    "front": "front",
    "facing_left": "left",
    "left": "left",
    "facing_right": "right",
    "right": "right",
}

# Mouth sprite folder names used by the production facial rig.
MOUTH_VIEW_DIR = {
    "facing_front": "front",
    "front": "front",
    "facing_left": "facing_left",
    "left": "facing_left",
    "facing_right": "facing_right",
    "right": "facing_right",
}

# Rhubarb visemes. The filename is the mapping key.
VISEME_FILES = {code: f"mouth_{code}.png" for code in contract.VISEMES}

# Resting mouths. Each matrix expression lists the Aiwake filenames that may fill it,
# in preference order. A name that is not on disk stays missing.
EXPRESSION_FILES = {
    "neutral": ("mouth_neutral.png", "mouth_X_neutral.png"),
    "happy": ("mouth_triumph.png", "mouth_happy.png"),
    "smug_smile": ("mouth_smug.png", "mouth_smug_smile.png"),
    "ironic": ("mouth_ironic.png",),
    "angry": ("mouth_angry.png",),
    "stressed_grimace": ("mouth_stressed_grimace.png",),
    "sad": ("mouth_sad.png",),
    "surprised": ("mouth_shock.png", "mouth_surprised.png"),
    "thoughtful": ("mouth_thoughtful.png",),
}

# Lid overlays. v14 is the signed-off Claude set; plain names are DeepSeek.
LID_FILES = {
    "eyes_half": ("eyelid_v14_half.png", "eyelid_half.png", "eyes_half.png"),
    "eyes_closed": ("eyelid_v14_blink.png", "eyelid_blink.png", "eyes_blink.png"),
}

BROW_FILES = {
    "brow_left": ("eyebrow_left.png",),
    "brow_right": ("eyebrow_right.png",),
}

# Flat-skin facing -> one CORE view. The other views stay missing.
FLAT_FACING = {
    "front": "front",
    "left": "left",
    "right": "right",
}

UNMAPPED_MOUTHS = ("mouth_O.png",)

# Missing resting mouths reuse the closest sprite that already exists.
# ``teeth`` means viseme D. The copy is an alias, never new art.
EXPRESSION_ALIASES = {
    "ironic": ("smug_smile",),
    "stressed_grimace": ("angry", "teeth"),
    "thoughtful": ("neutral",),
}

ROBOT_PROFILE = "robot_capsule"
ROBOT_VIEWS = ("front", "left", "right")
