"""Face landmarks the puppet matrix can read. Does not edit a pack.

``detect(image_rgba, view)`` returns pixel points. ``mouthAnchor``, ``eyeAnchor``
and ``browAnchor`` are the provider the matrix calls. See README.md.
"""
from .anchors import browAnchor, eyeAnchor, mouthAnchor
from .detect import detect, detect_dict
from .overlay import draw_overlay, save_overlay
from .types import FaceLandmarks, normalize_view

__all__ = [
    "FaceLandmarks",
    "browAnchor",
    "detect",
    "detect_dict",
    "draw_overlay",
    "eyeAnchor",
    "mouthAnchor",
    "normalize_view",
    "save_overlay",
]
