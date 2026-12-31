#!/usr/bin/env python3
"""Procedural painterly mouth synthesizer matched to any character plate.

Zero per-character constants, zero paid APIs. Samples the character's skin
CIELAB color and measures local linework color/weight near the eyes and nose,
then renders supersampled anti-aliased RGBA mouth sprites:
  - Rhubarb visemes: A, B, C, D, E, F, G, H, X
  - Emotion mouths: happy, sad, angry, surprised, thoughtful, smug

Public API:
    extract_plate_style(plate, view="front", space=None) -> PlateStyle
    render_mouth(name, style, view="front", size=(256, 160)) -> PIL.Image.Image
    synth_mouth_set(plate, view="front", space=None, size=(256, 160)) -> dict[str, PIL.Image.Image]
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

if __name__ == "__main__" and not __package__:
    # Allow running this file directly as well as with python -m.
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))
    __package__ = "products.animind_core.engine_v2"

from . import mouth_place as mp

VISEMES = ("A", "B", "C", "D", "E", "F", "G", "H", "X")
EMOTIONS = ("happy", "sad", "angry", "surprised", "thoughtful", "smug")
ALL_MOUTHS = VISEMES + EMOTIONS


@dataclass(frozen=True)
class PlateStyle:
    skin_rgb: tuple[int, int, int]
    skin_lab: tuple[float, float, float]
    lip_upper_rgb: tuple[int, int, int]
    lip_lower_rgb: tuple[int, int, int]
    lip_highlight_rgb: tuple[int, int, int]
    lip_shadow_rgb: tuple[int, int, int]
    inner_mouth_rgb: tuple[int, int, int]
    inner_deep_rgb: tuple[int, int, int]
    teeth_rgb: tuple[int, int, int]
    teeth_shadow_rgb: tuple[int, int, int]
    tongue_rgb: tuple[int, int, int]
    tongue_highlight_rgb: tuple[int, int, int]
    outline_rgb: tuple[int, int, int]
    outline_width_px: float  # at canonical 256px sprite width
    lip_fullness: float = 1.0  # vermilion thickness multiplier derived from plate style (skin chroma)


def _lab_to_rgb(L: float, a: float, b: float) -> tuple[int, int, int]:
    arr = np.array([[[np.clip(L, 0, 255), np.clip(a, 0, 255), np.clip(b, 0, 255)]]], dtype=np.uint8)
    rgb = cv2.cvtColor(arr, cv2.COLOR_LAB2RGB)[0, 0]
    return (int(rgb[0]), int(rgb[1]), int(rgb[2]))


def extract_plate_style(
    plate: Image.Image | np.ndarray | str | Path,
    view: str = "front",
    space: mp.MouthSpace | None = None,
) -> PlateStyle:
    """Measure skin color, lighting, and local linework directly from the plate."""
    v = mp.normalize_view(view)
    rgba, _ = mp._as_rgba_array(plate)
    rgb = rgba[..., :3]
    if space is None:
        space = mp.find_mouth_space(rgba, v)
    fg = mp._foreground_mask(rgba)
    skin, _, _ = mp._sample_skin_mask(rgb, fg, space.eye_left, space.eye_right)

    # Sample upper-cheek pure skin for accurate skin tone
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ey = space.eye_line_y
    ny = space.nose_pos[1]
    fh = space.face_height
    fw = space.face_width
    mx = space.center[0]
    cheek_m = np.zeros((h, w), dtype=bool)
    cy0 = max(0, int(ey + 0.16 * fh))
    cy1 = min(h, int(ny + 0.04 * fh))
    cx0 = max(0, int(mx - 0.38 * fw))
    cx1 = min(w, int(mx + 0.38 * fw))
    cheek_m[cy0:cy1, cx0:cx1] = True
    cheek_m &= skin & fg
    if int(cheek_m.sum()) >= 30:
        Ls, as_, bs = [float(np.median(lab[cheek_m, i])) for i in range(3)]
    else:
        Ls, as_, bs = space.skin_lab
    skin_rgb = _lab_to_rgb(Ls, as_, bs)

    # Lip colors derived strictly from skin LAB: darker + warmer/more saturated
    # Works equally for pale skin (rosy/terracotta lips) and dark red skin (deep crimson lips)
    red_excess = max(0.0, as_ - 134.0)
    L_up = max(18.0, Ls * 0.68 - 6.0)
    a_up = min(220.0, as_ + 14.0 + 0.12 * red_excess)
    b_up = 128.0 + (bs - 128.0) * 0.85

    L_lo = max(24.0, Ls * 0.80 - 2.0)
    a_lo = min(220.0, as_ + 11.0 + 0.08 * red_excess)
    b_lo = 128.0 + (bs - 128.0) * 0.90

    L_hi = min(244.0, L_lo + max(14.0, Ls * 0.13))
    a_hi = 128.0 + (a_lo - 128.0) * 0.72
    b_hi = 128.0 + (b_lo - 128.0) * 0.88

    L_sh = max(12.0, Ls * 0.56 - 6.0)
    a_sh = min(210.0, as_ + 4.0)
    b_sh = 128.0 + (bs - 128.0) * 0.95

    # Inner oral cavity: dark warm red-brown (NEVER pure black!)
    L_in = max(14.0, min(32.0, Ls * 0.18 + 4.0))
    a_in = min(178.0, 146.0 + 0.25 * red_excess)
    b_in = 136.0
    L_deep = max(8.0, L_in * 0.58)
    a_deep = min(168.0, 140.0 + 0.20 * red_excess)
    b_deep = 133.0

    # Soft off-white upper teeth (tinted subtly by skin warmth & luminance so never neon)
    L_te = max(188.0, min(234.0, 206.0 + 0.14 * (Ls - 128.0)))
    a_te = 128.0 + 0.06 * (as_ - 128.0)
    b_te = 132.0 + 0.08 * (bs - 128.0)
    teeth_shadow_rgb = _lab_to_rgb(L_te - 24.0, a_te + 2.0, b_te + 2.0)

    # Painterly tongue: muted rose-terracotta
    L_tg = max(36.0, min(108.0, Ls * 0.44 + 10.0))
    a_tg = min(198.0, 162.0 + 0.22 * red_excess)
    b_tg = 139.0
    L_tgh = min(135.0, L_tg + 22.0)

    # Measure plate linework color & weight near eyes/nose
    ly0 = max(0, int(ey - 0.14 * fh))
    ly1 = min(h, int(ny + 0.08 * fh))
    lx0 = max(0, int(mx - 0.36 * fw))
    lx1 = min(w, int(mx + 0.36 * fw))
    roi_L = lab[ly0:ly1, lx0:lx1, 0]
    roi_rgb = rgb[ly0:ly1, lx0:lx1]
    roi_fg = fg[ly0:ly1, lx0:lx1]
    dark_lines = (roi_L < Ls - 36.0) & roi_fg
    if int(dark_lines.sum()) >= 25:
        pts = roi_rgb[dark_lines]
        outline_rgb = tuple(int(np.percentile(pts[:, c], 30)) for c in range(3))
        # Estimate stroke thickness from distance transform of dark linework
        dt = cv2.distanceTransform(dark_lines.astype(np.uint8), cv2.DIST_L2, 3)
        vals = dt[dt > 0]
        stroke_plate_px = float(np.percentile(vals, 35) * 2.0) if vals.size > 0 else 2.0
        # Scale stroke thickness to canonical 256px sprite width
        canonical_mouth_w = max(24.0, space.recommended_mouth_width)
        outline_w = float(np.clip(stroke_plate_px * (256.0 / canonical_mouth_w) * 0.52, 1.4, 3.6))
    else:
        outline_rgb = _lab_to_rgb(max(12.0, Ls * 0.22), min(165.0, as_ + 4.0), bs)
        outline_w = 2.2

    # Lip fullness from plate style: warmer / more chromatic skin -> slightly fuller vermilion.
    # Chroma ~17-20 (pale plates) -> ~1.0; ~32 (warm) -> ~1.15; ~44 (deep red) -> ~1.27.
    skin_chroma = float(np.hypot(as_ - 128.0, bs - 128.0))
    lip_fullness = float(np.clip(1.0 + 0.0115 * (skin_chroma - 19.0), 0.92, 1.32))

    return PlateStyle(
        lip_fullness=lip_fullness,
        skin_rgb=skin_rgb,
        skin_lab=(Ls, as_, bs),
        lip_upper_rgb=_lab_to_rgb(L_up, a_up, b_up),
        lip_lower_rgb=_lab_to_rgb(L_lo, a_lo, b_lo),
        lip_highlight_rgb=_lab_to_rgb(L_hi, a_hi, b_hi),
        lip_shadow_rgb=_lab_to_rgb(L_sh, a_sh, b_sh),
        inner_mouth_rgb=_lab_to_rgb(L_in, a_in, b_in),
        inner_deep_rgb=_lab_to_rgb(L_deep, a_deep, b_deep),
        teeth_rgb=_lab_to_rgb(L_te, a_te, b_te),
        teeth_shadow_rgb=teeth_shadow_rgb,
        tongue_rgb=_lab_to_rgb(L_tg, a_tg, b_tg),
        tongue_highlight_rgb=_lab_to_rgb(L_tgh, a_tg - 4.0, b_tg),
        outline_rgb=outline_rgb,
        outline_width_px=outline_w,
    )


@dataclass(frozen=True)
class _MouthSpec:
    half_w: float        # normalized mouth half-width (relative to W)
    open_up: float       # upper inner lip rise from center
    open_dn: float       # lower inner lip drop from center
    corner_dy: float     # corner vertical offset (+ = down/sad, - = up/happy)
    upper_thick: float   # upper lip vermilion thickness
    lower_thick: float   # lower lip vermilion thickness
    teeth_frac: float    # fraction of cavity height occupied by upper teeth arch (0..0.6)
    lower_teeth: float   # subtle lower teeth hint (0..0.25)
    tongue_frac: float   # tongue dome height fraction (0..0.55)
    asymmetry: float = 0.0   # smug asymmetric corner lift
    roundness: float = 0.0   # 0 = classic tapered corners, 1 = pursed O/F


_SPECS: dict[str, _MouthSpec] = {
    # Rhubarb visemes A..H, X. open_up/open_dn are fractions of the 160px canvas height.
    "X":          _MouthSpec(0.37, 0.000, 0.000,  0.010, 0.046, 0.062, 0.00, 0.00, 0.00),
    "A":          _MouthSpec(0.35, 0.110, 0.230,  0.004, 0.044, 0.064, 0.30, 0.00, 0.40, roundness=0.42),
    "B":          _MouthSpec(0.38, 0.034, 0.052, -0.012, 0.044, 0.060, 0.50, 0.22, 0.00),
    "C":          _MouthSpec(0.36, 0.125, 0.250, -0.008, 0.042, 0.064, 0.28, 0.00, 0.40, roundness=0.40),
    "D":          _MouthSpec(0.37, 0.175, 0.360, -0.006, 0.040, 0.066, 0.26, 0.00, 0.36, roundness=0.46),
    "E":          _MouthSpec(0.34, 0.145, 0.285,  0.002, 0.044, 0.066, 0.26, 0.16, 0.34, roundness=0.50),
    "F":          _MouthSpec(0.19, 0.150, 0.195,  0.000, 0.054, 0.068, 0.14, 0.00, 0.24, roundness=0.95),
    "G":          _MouthSpec(0.36, 0.040, 0.060,  0.004, 0.044, 0.066, 0.58, 0.00, 0.00),
    "H":          _MouthSpec(0.36, 0.110, 0.220, -0.008, 0.042, 0.064, 0.28, 0.00, 0.46, roundness=0.38),
    # Emotion mouths
    "happy":      _MouthSpec(0.42, 0.085, 0.270, -0.165, 0.038, 0.086, 0.26, 0.00, 0.24, roundness=0.30),
    "sad":        _MouthSpec(0.35, 0.000, 0.000,  0.150, 0.042, 0.105, 0.00, 0.00, 0.00),
    "angry":      _MouthSpec(0.36, 0.055, 0.095,  0.070, 0.038, 0.054, 0.44, 0.36, 0.00),
    "surprised":  _MouthSpec(0.20, 0.230, 0.290,  0.006, 0.048, 0.064, 0.16, 0.00, 0.28, roundness=0.92),
    "thoughtful": _MouthSpec(0.32, 0.000, 0.000,  0.030, 0.046, 0.066, 0.00, 0.00, 0.00, asymmetry=-0.030),
    "smug":       _MouthSpec(0.38, 0.000, 0.000, -0.010, 0.046, 0.064, 0.00, 0.00, 0.00, asymmetry=0.140),
}


def _alpha_over(dst: np.ndarray, rgb: tuple[int, int, int] | np.ndarray, alpha: np.ndarray) -> None:
    """In-place premultiplied-safe Porter-Duff over on float32 RGBA canvas (0..255)."""
    sa = np.clip(alpha, 0.0, 1.0)[..., None]
    if isinstance(rgb, tuple):
        src_rgb = np.array(rgb, dtype=np.float32).reshape(1, 1, 3)
    else:
        src_rgb = rgb.astype(np.float32)
    da = dst[..., 3:4] / 255.0
    out_a = sa + da * (1.0 - sa)
    safe = np.where(out_a > 1e-5, out_a, 1.0)
    dst[..., :3] = (src_rgb * sa + dst[..., :3] * da * (1.0 - sa)) / safe
    dst[..., 3:4] = out_a * 255.0


def _curve_poly(xs: np.ndarray, y_top: np.ndarray, y_bot: np.ndarray) -> np.ndarray:
    pts_top = np.stack([xs, y_top], axis=-1)
    pts_bot = np.stack([xs[::-1], y_bot[::-1]], axis=-1)
    return np.round(np.concatenate([pts_top, pts_bot], axis=0)).astype(np.int32)


def render_mouth(
    name: str,
    style: PlateStyle,
    view: str = "front",
    size: tuple[int, int] = (256, 160),
) -> Image.Image:
    """Render one supersampled painterly RGBA mouth sprite matched to PlateStyle."""
    if name not in _SPECS:
        raise ValueError(f"Unknown mouth {name!r}; expected one of {ALL_MOUTHS}")
    spec = _SPECS[name]
    v = mp.normalize_view(view)

    # 2x supersampling for silky painterly edges
    ss = 2
    W, H = size[0] * ss, size[1] * ss
    canvas = np.zeros((H, W, 4), dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    cx = 0.50 * W
    cy = 0.46 * H
    hw = spec.half_w * W

    # Perspective foreshortening for 3/4 views
    left_scale = 0.78 if v == "three_quarter_left" else 1.0
    right_scale = 0.78 if v == "three_quarter_right" else 1.0
    n_pts = 96
    t = np.linspace(-1.0, 1.0, n_pts, dtype=np.float32)
    xs = np.where(t < 0, cx + t * hw * left_scale, cx + t * hw * right_scale)

    # Smooth taper envelopes
    u = np.abs(t)
    cos_env = np.clip(np.cos(0.5 * np.pi * u), 0.0, 1.0)
    arch_env = cos_env ** (0.55 if spec.roundness > 0.5 else (0.60 if spec.roundness > 0.2 else 0.80))
    taper_env = cos_env ** (0.85 if spec.roundness > 0.5 else 1.35)
    # Cupid's bow: subtle twin peaks at |t| ~ 0.24, slight dip at center t = 0
    cupid = (1.0 - 0.16 * np.exp(-((t / 0.14) ** 2)) + 0.14 * np.exp(-(((u - 0.24) / 0.16) ** 2))) * (cos_env ** 1.15)
    if spec.roundness > 0.6:
        cupid = 0.35 * cupid + 0.65 * (cos_env ** 0.75)

    # Baseline parting curve (corner smile/frown + smug asymmetry)
    corner_curve = (u ** 1.8) * (spec.corner_dy * H)
    asym_curve = t * (u ** 1.1) * (-spec.asymmetry * H)
    y_part = cy + corner_curve + asym_curve

    # Inner cavity contours
    open_up_px = spec.open_up * H
    open_dn_px = spec.open_dn * H
    is_open = (open_up_px + open_dn_px) > (0.015 * H)
    y_in_up = y_part - open_up_px * (arch_env ** 0.92)
    y_in_dn = y_part + open_dn_px * (arch_env ** 0.85)

    # Outer vermilion lip contours
    fullness = float(getattr(style, "lip_fullness", 1.0))
    up_th = spec.upper_thick * H * fullness
    lo_th = spec.lower_thick * H * fullness
    y_out_up = y_in_up - up_th * cupid
    y_out_dn = y_in_dn + lo_th * (taper_env ** 0.82)

    # 0. Happy: hint of cheek lift above the raised corners (soft, low alpha, fades to nothing)
    if name == "happy":
        cheek = np.zeros((H, W), dtype=np.float32)
        for ex, ey_pt in [(xs[0], y_part[0]), (xs[-1], y_part[-1])]:
            cv2.ellipse(
                cheek,
                (int(round(ex - np.sign(ex - cx) * 0.02 * W)), int(round(ey_pt - 0.20 * H))),
                (int(round(0.11 * W)), int(round(0.07 * H))),
                0, 0, 360, 1.0, -1, cv2.LINE_AA,
            )
        cheek = cv2.GaussianBlur(cheek, (0, 0), sigmaX=8.0 * ss, sigmaY=6.0 * ss)
        blush = tuple(int(round(0.42 * a_ + 0.58 * b_)) for a_, b_ in zip(style.skin_rgb, style.lip_lower_rgb))
        _alpha_over(canvas, blush, cheek * 0.34)

    # 1. Subtle lower-lip underside shadow (grounds the mouth onto skin, zero hard box!)
    sh_mask = np.zeros((H, W), dtype=np.float32)
    y_sh_top = y_out_dn - 0.15 * lo_th * taper_env
    y_sh_bot = y_out_dn + 0.62 * lo_th * (cos_env ** 1.5)
    cv2.fillPoly(sh_mask, [_curve_poly(xs, y_sh_top, y_sh_bot)], 1.0)
    sh_mask = cv2.GaussianBlur(sh_mask, (0, 0), sigmaX=4.5 * ss, sigmaY=3.2 * ss)
    _alpha_over(canvas, style.lip_shadow_rgb, sh_mask * 0.30)

    t_img = np.clip((xx - cx) / max(4.0, hw), -1.0, 1.0)

    # 2. Inner oral cavity + upper teeth arch + tongue (for open visemes/emotions)
    cav_mask = np.zeros((H, W), dtype=np.float32)
    if is_open:
        cv2.fillPoly(cav_mask, [_curve_poly(xs, y_in_up, y_in_dn)], 1.0)
        cav_soft = cv2.GaussianBlur(cav_mask, (0, 0), sigmaX=0.9 * ss, sigmaY=0.9 * ss)
        # Depth gradient: deeper/darker toward top-center throat, slightly warmer lower front
        cav_y0 = float(y_in_up.min())
        cav_y1 = float(y_in_dn.max())
        depth_t = np.clip((yy - cav_y0) / max(1.0, cav_y1 - cav_y0), 0.0, 1.0)[..., None]
        c_deep = np.array(style.inner_deep_rgb, dtype=np.float32).reshape(1, 1, 3)
        c_mid = np.array(style.inner_mouth_rgb, dtype=np.float32).reshape(1, 1, 3)
        cav_rgb = c_deep * (1.0 - 0.75 * depth_t) + c_mid * (0.75 * depth_t)
        _alpha_over(canvas, cav_rgb, cav_soft)

        # Tongue dome resting in lower cavity
        if spec.tongue_frac > 0.01:
            tg_mask = np.zeros((H, W), dtype=np.float32)
            tg_h = (open_up_px + open_dn_px) * spec.tongue_frac
            # Twin-lobed soft tongue dome
            tg_dome = np.clip(1.0 - (t / 0.52) ** 2, 0.0, 1.0) ** 0.65
            y_tg_top = y_in_dn - tg_h * tg_dome
            y_tg_bot = y_in_dn + 4.0 * ss
            cv2.fillPoly(tg_mask, [_curve_poly(xs, y_tg_top, y_tg_bot)], 1.0)
            tg_mask = cv2.GaussianBlur(tg_mask, (0, 0), sigmaX=1.6 * ss, sigmaY=1.6 * ss) * cav_soft
            # Soft top highlight on tongue dome
            tg_top_ref = float(y_tg_top.min())
            tg_hl = np.exp(-(((yy - (tg_top_ref + 0.30 * tg_h)) / max(2.0, 0.35 * tg_h)) ** 2))
            tg_hl *= np.exp(-(((xx - cx) / max(4.0, 0.48 * hw)) ** 2))
            c_tg = np.array(style.tongue_rgb, dtype=np.float32).reshape(1, 1, 3)
            c_tgh = np.array(style.tongue_highlight_rgb, dtype=np.float32).reshape(1, 1, 3)
            tg_rgb = c_tg * (1.0 - 0.55 * tg_hl[..., None]) + c_tgh * (0.55 * tg_hl[..., None])
            _alpha_over(canvas, tg_rgb, tg_mask * 0.96)

        # Continuous soft off-white upper teeth arch (NOT 3 separate boxes!)
        if spec.teeth_frac > 0.01:
            te_mask = np.zeros((H, W), dtype=np.float32)
            te_h = (open_up_px + open_dn_px) * spec.teeth_frac
            # Slightly curved arch following upper lip, gently rounded bottom edge
            # Curved row: tallest at center, tapering toward the corners (an arc, not a flat band)
            te_env = np.clip(cos_env ** 0.85, 0.0, 1.0) * np.clip(1.0 - (u ** 4), 0.0, 1.0)
            # Tuck the top of the row up behind the upper lip (lip is painted afterwards)
            y_te_top = y_in_up - 0.9 * up_th * cupid - 2.0 * ss
            scallop = 0.10 * te_h * (0.5 + 0.5 * np.cos(t * np.pi * 7.0)) * te_env
            y_te_bot = y_in_up + te_h * te_env - scallop
            cv2.fillPoly(te_mask, [_curve_poly(xs, y_te_top, y_te_bot)], 1.0)
            te_mask = cv2.GaussianBlur(te_mask, (0, 0), sigmaX=1.1 * ss, sigmaY=1.1 * ss) * cav_soft
            # Gentle upper-lip cast shadow at top + side falloff toward mouth corners
            side_shade = np.clip(1.0 - 0.42 * (((xx - cx) / max(4.0, hw * 0.85)) ** 2), 0.55, 1.0)
            y_te_local = np.interp(xx[0], xs, y_in_up)[None, :]
            top_shade = np.clip((yy - y_te_local) / max(3.0, 0.35 * te_h), 0.0, 1.0)
            # Shaded where it emerges from under the lip, brighter toward the biting edge
            lit = (0.18 + 0.52 * top_shade) * side_shade
            c_te = np.array(style.teeth_rgb, dtype=np.float32).reshape(1, 1, 3)
            c_tes = np.array(style.teeth_shadow_rgb, dtype=np.float32).reshape(1, 1, 3)
            # Soft vertical tooth separations (shading only, never separate boxes)
            grooves = 0.22 * (0.5 + 0.5 * np.cos(t_img * np.pi * 7.0)) ** 2
            lit = np.clip(lit * (1.0 - grooves), 0.0, 1.0)
            te_rgb = c_tes * (1.0 - lit[..., None]) + c_te * lit[..., None]
            _alpha_over(canvas, te_rgb, te_mask * 0.96)

        # Optional subtle lower teeth hint (B, angry)
        if spec.lower_teeth > 0.01:
            lt_mask = np.zeros((H, W), dtype=np.float32)
            lt_h = (open_up_px + open_dn_px) * spec.lower_teeth
            y_lt_top = y_in_dn - lt_h * (cos_env ** 0.85)
            y_lt_bot = y_in_dn + 2.0 * ss
            cv2.fillPoly(lt_mask, [_curve_poly(xs, y_lt_top, y_lt_bot)], 1.0)
            lt_mask = cv2.GaussianBlur(lt_mask, (0, 0), sigmaX=1.1 * ss, sigmaY=1.1 * ss) * cav_soft
            _alpha_over(canvas, style.teeth_shadow_rgb, lt_mask * 0.82)

    # 3. Lower lip (painterly gradient + soft center highlight)
    lo_mask = np.zeros((H, W), dtype=np.float32)
    cv2.fillPoly(lo_mask, [_curve_poly(xs, y_in_dn - 0.8 * ss, y_out_dn)], 1.0)
    lo_soft = cv2.GaussianBlur(lo_mask, (0, 0), sigmaX=1.4 * ss, sigmaY=1.4 * ss)
    # Soft specular sheen in middle of lower lip + corner darkening
    lo_mid_y = float(np.median(0.5 * (y_in_dn + y_out_dn)))
    hl_y = np.exp(-(((yy - (lo_mid_y - 0.08 * lo_th)) / max(2.0, 0.42 * lo_th)) ** 2))
    hl_x = np.exp(-(((xx - cx) / max(4.0, 0.42 * hw)) ** 2))
    hl = hl_x * hl_y
    corner_dim = np.clip(1.0 - 0.30 * (((xx - cx) / max(4.0, hw)) ** 2), 0.68, 1.0)[..., None]
    c_lo = np.array(style.lip_lower_rgb, dtype=np.float32).reshape(1, 1, 3) * corner_dim
    c_hi = np.array(style.lip_highlight_rgb, dtype=np.float32).reshape(1, 1, 3)
    lo_rgb = c_lo * (1.0 - 0.58 * hl[..., None]) + c_hi * (0.58 * hl[..., None])
    _alpha_over(canvas, lo_rgb, lo_soft * 0.90)

    # 4. Upper lip (slightly in downward shadow, richer tone, Cupid's bow)
    up_mask = np.zeros((H, W), dtype=np.float32)
    lip_overlap = 0.0
    if is_open and spec.teeth_frac > 0.01:
        lip_overlap = 0.40 * (open_up_px + open_dn_px) * spec.teeth_frac
    y_up_inner = y_in_up + 0.8 * ss + lip_overlap * (arch_env ** 0.6)
    cv2.fillPoly(up_mask, [_curve_poly(xs, y_out_up, y_up_inner)], 1.0)
    up_soft = cv2.GaussianBlur(up_mask, (0, 0), sigmaX=1.3 * ss, sigmaY=1.3 * ss)
    up_y0 = float(y_out_up.min())
    up_y1 = float(y_in_up.max())
    up_grad = np.clip((yy - up_y0) / max(2.0, up_y1 - up_y0), 0.0, 1.0)[..., None]
    c_up = np.array(style.lip_upper_rgb, dtype=np.float32).reshape(1, 1, 3)
    c_sh = np.array(style.lip_shadow_rgb, dtype=np.float32).reshape(1, 1, 3)
    up_rgb = (c_up * (1.0 - 0.25 * up_grad) + c_sh * (0.25 * up_grad)) * corner_dim
    _alpha_over(canvas, up_rgb, up_soft * 0.93)

    # 5. Matched linework strokes (tapered at corners, matching plate's measured stroke weight & color)
    sw_base = max(1.2, style.outline_width_px * ss)

    def _draw_tapered_stroke(y_curve: np.ndarray, width_mult: float, opacity: float) -> None:
        stroke_mask = np.zeros((H, W), dtype=np.float32)
        pts = np.round(np.stack([xs, y_curve], axis=-1)).astype(np.int32)
        thick = max(1, int(round(sw_base * width_mult)))
        cv2.polylines(stroke_mask, [pts], isClosed=False, color=1.0, thickness=thick, lineType=cv2.LINE_AA)
        # Taper smoothly toward mouth corners
        x_env = np.clip(1.0 - 0.55 * (((xx - cx) / max(4.0, hw)) ** 2), 0.35, 1.0)
        stroke_mask = cv2.GaussianBlur(stroke_mask, (0, 0), sigmaX=0.75 * ss, sigmaY=0.75 * ss) * x_env
        _alpha_over(canvas, style.outline_rgb, stroke_mask * opacity)

    if is_open:
        _draw_tapered_stroke(y_in_up, 0.95, 0.80)
        _draw_tapered_stroke(y_in_dn, 0.68, 0.55)
        _draw_tapered_stroke(y_out_up, 0.55, 0.32)
        _draw_tapered_stroke(y_out_dn, 0.50, 0.28)
    else:
        # Closed mouth: crisp tapered lip parting line + gentle outer lip definition
        _draw_tapered_stroke(y_part, 1.10, 0.88)
        _draw_tapered_stroke(y_out_up, 0.52, 0.30)
        _draw_tapered_stroke(y_out_dn, 0.48, 0.26)
        # Tiny corner crease dimples
        dimple = np.zeros((H, W), dtype=np.float32)
        for ex, ey_pt in [(xs[0], y_part[0]), (xs[-1], y_part[-1])]:
            cv2.circle(dimple, (int(round(ex)), int(round(ey_pt))), max(2, int(round(sw_base * 1.1))), 1.0, -1, cv2.LINE_AA)
        dimple = cv2.GaussianBlur(dimple, (0, 0), sigmaX=2.2 * ss, sigmaY=2.2 * ss)
        _alpha_over(canvas, style.outline_rgb, dimple * 0.32)

    # Zero-out outermost 2px border so alpha border is guaranteed clean
    canvas[:2 * ss, :, 3] = 0
    canvas[-2 * ss:, :, 3] = 0
    canvas[:, :2 * ss, 3] = 0
    canvas[:, -2 * ss:, 3] = 0

    rgba_u8 = np.clip(canvas, 0, 255).astype(np.uint8)
    # Premultiplied Lanczos downsample from 2x supersampled canvas
    out_arr = mp._resize_premultiplied(rgba_u8, size[0], size[1])
    return Image.fromarray(out_arr)


def synth_mouth_set(
    plate: Image.Image | np.ndarray | str | Path,
    view: str = "front",
    space: mp.MouthSpace | None = None,
    size: tuple[int, int] = (256, 160),
    names: tuple[str, ...] | None = None,
) -> dict[str, Image.Image]:
    """Synthesize plate-matched RGBA mouths (default: all 15 visemes A..H/X + 6 emotions)."""
    style = extract_plate_style(plate, view=view, space=space)
    target = ALL_MOUTHS if names is None else names
    return {name: render_mouth(name, style, view=view, size=size) for name in target}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Procedural painterly mouth synthesizer")
    p.add_argument("--plate", required=True, help="Character plate path")
    p.add_argument("--view", default="front", help="front | three_quarter_left | three_quarter_right")
    p.add_argument("--out", required=True, help="Output directory for RGBA mouth PNGs + preview sheet")
    args = p.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    style = extract_plate_style(args.plate, view=args.view)
    sprites = {name: render_mouth(name, style, view=args.view) for name in ALL_MOUTHS}
    for name, im in sprites.items():
        im.save(out_dir / f"{name}.png")

    # Save a 5x3 preview sheet over the character's sampled skin color!
    cols, rows = 5, 3
    cw, ch = 220, 150
    sheet = Image.new("RGB", (cols * cw, rows * (ch + 20)), style.skin_rgb)
    from PIL import ImageDraw
    draw = ImageDraw.Draw(sheet)
    for idx, name in enumerate(ALL_MOUTHS):
        r, c = divmod(idx, cols)
        x0, y0 = c * cw, r * (ch + 20)
        im = sprites[name].copy()
        im.thumbnail((cw - 16, ch - 12), Image.Resampling.LANCZOS)
        sheet.paste(im, (x0 + (cw - im.width) // 2, y0 + 20 + (ch - im.height) // 2), im)
        draw.rectangle((x0, y0, x0 + cw, y0 + 18), fill=(24, 24, 28))
        draw.text((x0 + 8, y0 + 3), name, fill=(230, 230, 235))
    sheet.save(out_dir / "mouth_synth_preview.png")
    print(f"Saved {len(sprites)} mouths + preview to {out_dir}")
    print(f"Style: skin={style.skin_rgb} lip_up={style.lip_upper_rgb} lip_lo={style.lip_lower_rgb} inner={style.inner_mouth_rgb} outline={style.outline_rgb} w={style.outline_width_px:.2f}px")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
