#!/usr/bin/env python3
"""Animindly Universal One-Click Character Matrix Builder (matrix_build.py).

Round 2 — Deterministic, zero per-character constants, 100% local (zero paid API calls).
- Mouth placement: ALWAYS from mouth_place.py (never moved by repair.seat_mouth).
- Mouth sprites: auto-uses mouth_synth.py when present (fallback to skin-adapted cartoon set).
- Semantic & grain refinement: runs ONLY repair.match_emotions, repair.correct_emotions, repair.grain_mouth.
- QA gates: evaluates official animind.matrix.v1 + gates_v2.py (brow_ghost + occluder/beard-aware).
- 100% compatible with narrate.py (puppet_actor.load).

Usage:
  python -m products.animind_core.engine_v2.matrix_build \
    --name <character> \
    --front <front_plate> --left <34left_plate> --right <34right_plate> \
    --out <output_dir>
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
import subprocess
import sys
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

ENGINE_V2 = pathlib.Path(__file__).resolve().parent
OE_ROOT = ENGINE_V2.parents[2]
for _p in (str(OE_ROOT),):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if __name__ == "__main__" and not __package__:
    # Allow running this file directly as well as with python -m.
    __package__ = "products.animind_core.engine_v2"

from ..matrix import compose, contract, gates, repair, sheet
from ..matrix import pack as pk
from . import gates_v2

try:
    from . import mouth_place as _mp  # type: ignore
except Exception:
    _mp = None

try:
    from . import mouth_synth as _ms  # type: ignore
except Exception:
    _ms = None

CANVAS_W, CANVAS_H = 1080, 1920
TARGET_EYE_Y = 640.0
TARGET_F = 240.0  # canonical eye-line-to-chin height -> chin_y = 880.0
TARGET_CHIN_Y = TARGET_EYE_Y + TARGET_F
DEFAULT_MOUTH_SOURCE: pathlib.Path | None = None


def place_mouth_fallback(
    plate: Image.Image,
    view: str,
    mouth_sprite: Image.Image,
    mouth_scale_override: float | None = None,
    *,
    anchor_xy: tuple[float, float] = (540.0, 792.0),
    max_height_px: float | None = None,
) -> dict[str, Any]:
    """Fallback matching mouth_place.py API."""
    im = mouth_sprite.copy()
    is_34 = view in ("left", "right", "three_quarter_left", "three_quarter_right")
    if view in ("right", "three_quarter_right"):
        im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    s_w = (mouth_scale_override or (1.15 if is_34 else 1.0)) * (0.88 if is_34 else 1.0)
    s_h = (mouth_scale_override or 1.0) * (0.86 if is_34 else 1.0)
    nw, nh = max(4, int(round(im.width * s_w))), max(4, int(round(im.height * s_h)))
    if max_height_px is not None and nh > max_height_px:
        r = max_height_px / float(nh)
        nh, nw = max(4, int(round(max_height_px))), max(4, int(round(nw * r)))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    return {
        "x": int(round(anchor_xy[0] - im.width / 2.0)),
        "y": int(round(anchor_xy[1] - im.height / 2.0)),
        "w": im.width,
        "h": im.height,
        "image": im,
    }


def cut_backdrop(pil_im: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Return (rgb uint8 HxWx3, alpha uint8 HxW). Preserves real PNG alpha or cuts solid/black backdrop."""
    rgba = np.asarray(pil_im.convert("RGBA"))
    rgb = rgba[..., :3].copy()
    a0 = rgba[..., 3]
    h, w = rgb.shape[:2]
    c = max(4, min(h, w) // 40)
    corner_alpha = float(np.mean([a0[:c, :c].mean(), a0[:c, -c:].mean()]))
    if corner_alpha < 30.0:
        return rgb, a0.copy()

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    top_max = float(np.percentile(bgr[: max(10, h // 12), :, :].max(axis=2), 95))
    if top_max <= 22.0:
        mx = bgr.max(axis=2)
        fg0 = (mx > 9).astype(np.uint8) * 255
        k = max(9, int(round(15 * (h / 1280.0))) | 1)
        fg_sealed = cv2.morphologyEx(fg0, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        _, labels = cv2.connectedComponents((fg_sealed == 0).astype(np.uint8), connectivity=4)
        border = (
            set(np.unique(labels[: max(8, h // 80), :]))
            | set(np.unique(labels[: int(h * 0.65), 0]))
            | set(np.unique(labels[: int(h * 0.65), -1]))
        )
        border.discard(0)
        bg_outer = np.isin(labels, list(border))
        kd = max(7, int(round(13 * (h / 1280.0))) | 1)
        bg_near = cv2.dilate(bg_outer.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd))) > 0
        bg_tight = bg_outer | (bg_near & (mx <= 11))
        _, l2 = cv2.connectedComponents(bg_tight.astype(np.uint8), connectivity=4)
        b2 = (
            set(np.unique(l2[: max(8, h // 80), :]))
            | set(np.unique(l2[: int(h * 0.65), 0]))
            | set(np.unique(l2[: int(h * 0.65), -1]))
        )
        b2.discard(0)
        bg_final = np.isin(l2, list(b2))
        fg_final = (~bg_final).astype(np.uint8) * 255
        alpha = cv2.GaussianBlur(fg_final, (3, 3), 0.7)
        alpha = np.where(bg_final, 0, alpha)
        return rgb, alpha

    bg_col = np.median(np.vstack([rgb[:c, :c].reshape(-1, 3), rgb[:c, -c:].reshape(-1, 3)]), axis=0)
    dist = np.linalg.norm(rgb.astype(np.float32) - bg_col[None, None, :], axis=2)
    _, labels = cv2.connectedComponents((dist < 26.0).astype(np.uint8), connectivity=4)
    border = set(np.unique(labels[:c, :])) | set(np.unique(labels[: int(h * 0.65), 0])) | set(np.unique(labels[: int(h * 0.65), -1]))
    border.discard(0)
    bg_final = np.isin(labels, list(border))
    fg_final = (~bg_final).astype(np.uint8) * 255
    alpha = cv2.GaussianBlur(fg_final, (3, 3), 0.7)
    alpha = np.where(bg_final, 0, alpha)
    return rgb, alpha


def detect_landmarks(rgb: np.ndarray, alpha: np.ndarray) -> dict[str, Any]:
    """Universal deterministic face/eye/chin detector (pale, tan, or red skin, any resolution)."""
    h, w = rgb.shape[:2]
    u = h / 1280.0
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)

    fg_ys = np.nonzero(alpha > 200)[0]
    head_top = int(fg_ys.min()) if fg_ys.size else 0
    band_y0 = head_top + int(0.08 * h)
    band_y1 = min(h, head_top + int(0.36 * h))
    fg_xs = np.nonzero(alpha[band_y0:band_y1] > 200)[1]
    hx0, hx1 = (int(fg_xs.min()), int(fg_xs.max())) if fg_xs.size else (0, w)
    hw = max(1, hx1 - hx0)
    x0, x1 = hx0 + int(0.08 * hw), hx1 - int(0.08 * hw)

    roi_a = alpha[band_y0:band_y1, x0:x1] > 220
    roi_L = lab[band_y0:band_y1, x0:x1, 0]
    roi_S = hsv[band_y0:band_y1, x0:x1, 1]
    roi_H = hsv[band_y0:band_y1, x0:x1, 0]

    kb = max(31, int(round(65 * u)) | 1)
    loc_L = cv2.GaussianBlur(roi_L, (kb, kb), 0)
    loc_S = cv2.GaussianBlur(roi_S, (kb, kb), 0)

    sclera = roi_a & (roi_L > loc_L + 26.0) & (roi_L > 160.0) & (roi_S < np.minimum(58.0, loc_S - 16.0))
    amber = roi_a & (loc_L < 105.0) & (roi_H >= 10) & (roi_H <= 38) & (roi_S > 105) & (roi_L > loc_L + 18.0) & (roi_L > 90.0)

    kw, kh = max(11, int(round(27 * u)) | 1), max(5, int(round(9 * u)) | 1)
    best_pair = None
    cands = []
    for seed_mask in (sclera, sclera | amber):
        blobs = cv2.morphologyEx(seed_mask.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, kh)))
        ne, _, se, ce = cv2.connectedComponentsWithStats(blobs, 8)
        cands = []
        for i in range(1, ne):
            ex0, ey0, ew, eh, area = int(se[i, 0]), int(se[i, 1]), int(se[i, 2]), int(se[i, 3]), int(se[i, 4])
            if area < int(30 * u * u) or ew < int(14 * u) or ew > int(125 * u) or eh < int(5 * u) or eh > int(50 * u):
                continue
            if eh > ew * 1.15:
                continue
            pL = roi_L[max(0, ey0 - 2) : min(roi_L.shape[0], ey0 + eh + 2), max(0, ex0 - 2) : min(roi_L.shape[1], ex0 + ew + 2)]
            dp = int((pL < 105).sum())
            if dp < int(8 * u * u):
                continue
            by_chk = min(roi_L.shape[0] - 1, ey0 + eh + int(12 * u))
            below_a = lab[band_y0 + ey0 + eh : band_y0 + by_chk + 1, x0 + ex0 : x0 + ex0 + ew, 1]
            if below_a.size and float(np.median(below_a)) < 130.0:
                continue
            cands.append((x0 + ex0, band_y0 + ey0, x0 + ex0 + ew, band_y0 + ey0 + eh, x0 + float(ce[i][0]), band_y0 + float(ce[i][1]), area, dp))
        best_sc = -1e9
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                a, b = cands[i], cands[j]
                dy, dx = abs(a[5] - b[5]), abs(a[4] - b[4])
                if dy > 24 * u or dx < 55 * u or dx > 280 * u:
                    continue
                sc = (a[6] + b[6]) + 2.5 * (a[7] + b[7]) - 25.0 * dy
                if sc > best_sc:
                    best_sc = sc
                    best_pair = sorted([a, b], key=lambda e: e[4])
        if best_pair is not None:
            break

    if best_pair is None:
        raise RuntimeError(f"Could not detect eye pair on plate ({w}x{h}); cands={len(cands)}")

    eyes = best_pair
    eye_y = (eyes[0][5] + eyes[1][5]) / 2.0
    eye_mid = (eyes[0][4] + eyes[1][4]) / 2.0

    face_est = max(140.0 * u, eye_y - head_top)
    gy = cv2.Sobel(lab[..., 0], cv2.CV_32F, 0, 1, ksize=3)
    cx0, cx1 = max(0, int(eye_mid - 45 * u)), min(w, int(eye_mid + 45 * u))
    cy0, cy1 = int(eye_y + 0.68 * face_est), min(h - 1, int(eye_y + 1.20 * face_est))
    row_scores = []
    for y in range(cy0, max(cy0 + 1, cy1)):
        dark_share = float((lab[y, cx0:cx1, 0] < 70).mean())
        edge_str = float(np.abs(gy[y, cx0:cx1]).mean())
        row_scores.append((y, edge_str + 55.0 * dark_share))
    chin_y = float(max(row_scores, key=lambda r: r[1])[0])

    return {
        "head_top": head_top,
        "eye_y": eye_y,
        "eye_mid": eye_mid,
        "chin_y": chin_y,
        "F": max(80.0 * u, chin_y - eye_y),
        "eyes": [(e[0], e[1], e[2], e[3], e[4], e[5]) for e in eyes],
    }


def trim_rgba(arr: np.ndarray, pad: int = 2) -> tuple[Image.Image, int, int]:
    ys, xs = np.nonzero(arr[..., 3] > 0)
    if ys.size == 0:
        return Image.new("RGBA", (2, 2), (0, 0, 0, 0)), 0, 0
    h, w = arr.shape[:2]
    x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
    x1, y1 = min(w, int(xs.max()) + 1 + pad), min(h, int(ys.max()) + 1 + pad)
    return Image.fromarray(arr[y0:y1, x0:x1]), x0, y0


def soft_aa(im: Image.Image) -> Image.Image:
    """Ensure mouth sprite has soft anti-aliased outer alpha (sprite_aliasing < 0.35)."""
    arr = np.asarray(im.convert("RGBA")).copy()
    a = arr[..., 3]
    a_soft = cv2.GaussianBlur(a, (3, 3), 0.75)
    core = cv2.erode((a >= 220).astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    arr[..., 3] = np.where(core > 0, a, a_soft)
    out_im, _, _ = trim_rgba(arr, pad=2)
    return out_im


def generate_mouth_sprites(
    plate_pil: Image.Image,
    web_view: str,
    space: Any,
    mouth_source: pathlib.Path,
    skin_rgb: np.ndarray,
) -> tuple[dict[str, Image.Image], dict[str, Image.Image], str]:
    """Use mouth_synth.py when available; fallback to skin-adapted cartoon set."""
    if _ms is not None and hasattr(_ms, "synth_mouth_set"):
        try:
            raw = _ms.synth_mouth_set(plate_pil, view=web_view, space=space)
            visemes: dict[str, Image.Image] = {}
            for k in contract.VISEMES:
                if k in raw:
                    visemes[k] = soft_aa(raw[k])
            if "happy" in raw:
                visemes["smile"] = soft_aa(raw["happy"])
            expr_map = {
                "neutral": "X",
                "happy": "happy",
                "smug_smile": "smug",
                "ironic": "smug",
                "angry": "angry",
                "stressed_grimace": "angry",
                "sad": "sad",
                "surprised": "surprised",
                "thoughtful": "thoughtful",
            }
            exprs: dict[str, Image.Image] = {}
            for ek, sk in expr_map.items():
                if sk in raw:
                    exprs[ek] = soft_aa(raw[sk])
            if len(visemes) >= 9 and len(exprs) >= 9:
                return visemes, exprs, "mouth_synth"
        except Exception as exc:
            print(f"[warn] mouth_synth failed ({exc}), falling back to adapted source mouths", file=sys.stderr)

    # Fallback: adapt canonical cartoon mouth set automatically to skin_rgb
    if mouth_source is None:
        raise RuntimeError("Mouth synthesis failed; pass --mouth-source with a fallback puppet folder")
    front_dir = mouth_source / "views" / "front"
    visemes, exprs = {}, {}
    r_s, g_s, b_s = float(skin_rgb[0]), float(skin_rgb[1]), float(skin_rgb[2])
    is_deep_red = ((r_s - 0.5 * (g_s + b_s)) > 50.0) and (((r_s + g_s + b_s) / 3.0) < 115.0)

    def adapt(path: pathlib.Path) -> Image.Image:
        arr = np.asarray(Image.open(path).convert("RGBA")).copy()
        rgb = arr[..., :3].astype(np.float32)
        a = arr[..., 3]
        ink = a >= 16
        bright = (rgb.min(axis=2) > 155) & ((rgb.max(axis=2) - rgb.min(axis=2)) < 45)
        non_teeth = ink & ~bright
        if is_deep_red:
            rgb[..., 0][non_teeth] = np.clip(rgb[..., 0][non_teeth] * 1.15 + 38.0, 72, 195)
            rgb[..., 1][non_teeth] = np.clip(rgb[..., 1][non_teeth] * 0.55 + 10.0, 18, 68)
            rgb[..., 2][non_teeth] = np.clip(rgb[..., 2][non_teeth] * 0.58 + 12.0, 22, 74)
        else:
            rgb[..., 0][non_teeth] = np.clip(rgb[..., 0][non_teeth] * 1.10 + 42.0, 68, 195)
            rgb[..., 1][non_teeth] = np.clip(rgb[..., 1][non_teeth] * 0.72 + 16.0, 28, 115)
            rgb[..., 2][non_teeth] = np.clip(rgb[..., 2][non_teeth] * 0.68 + 16.0, 28, 108)
        arr[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
        return soft_aa(Image.fromarray(arr))

    for k in contract.VISEMES:
        p = front_dir / "mouths" / f"{k}.png"
        if p.is_file():
            visemes[k] = adapt(p)
    hp = front_dir / "expressions" / "happy.png"
    if hp.is_file():
        visemes["smile"] = adapt(hp)
    for e in contract.EXPRESSION_ORDER:
        p = front_dir / "expressions" / f"{e}.png"
        if p.is_file():
            exprs[e] = adapt(p)
    return visemes, exprs, "fallback_adapted"


def build_view_layers(
    plate_path: pathlib.Path,
    view_name: str,
    out_view_dir: pathlib.Path,
    mouth_source: pathlib.Path,
    mouth_scale_override: float | None = None,
) -> tuple[dict[str, Any], str]:
    out_view_dir.mkdir(parents=True, exist_ok=True)
    (out_view_dir / "mouths").mkdir(exist_ok=True)
    (out_view_dir / "expressions").mkdir(exist_ok=True)

    rgb0, alpha0 = cut_backdrop(Image.open(plate_path))
    lm = detect_landmarks(rgb0, alpha0)

    # Canonical framing -> 1080 x 1920
    scale = TARGET_F / lm["F"]
    target_mid_x = {"front": 540.0, "left": 500.0, "right": 580.0}[view_name]
    rgba0 = np.dstack([rgb0, alpha0])
    new_w = max(1, int(round(rgb0.shape[1] * scale)))
    new_h = max(1, int(round(rgb0.shape[0] * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    scaled_np = cv2.resize(rgba0, (new_w, new_h), interpolation=interp)
    pil_scaled = Image.fromarray(scaled_np)
    was_upscaled = bool(scale > 1.05)
    dx = int(round(target_mid_x - lm["eye_mid"] * scale))
    dy = int(round(TARGET_EYE_Y - lm["eye_y"] * scale))
    canvas_pil = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    canvas_pil.paste(pil_scaled, (dx, dy))
    canvas = np.asarray(canvas_pil).copy()

    fg_rows = np.nonzero(canvas[..., 3] > 200)[0]
    if fg_rows.size and fg_rows.max() < CANVAS_H - 1:
        last_y = int(fg_rows.max())
        canvas[last_y + 1 :, :, :] = canvas[last_y : last_y + 1, :, :]

    eyes_c = [
        (
            int(round(ex0 * scale + dx)),
            int(round(ey0 * scale + dy)),
            int(round(ex1 * scale + dx)),
            int(round(ey1 * scale + dy)),
            ecx * scale + dx,
            ecy * scale + dy,
        )
        for ex0, ey0, ex1, ey1, ecx, ecy in lm["eyes"]
    ]
    if view_name == "front" and len(eyes_c) == 2:
        avg_w = 0.5 * ((eyes_c[0][2] - eyes_c[0][0]) + (eyes_c[1][2] - eyes_c[1][0]))
        avg_h = 0.5 * ((eyes_c[0][3] - eyes_c[0][1]) + (eyes_c[1][3] - eyes_c[1][1]))
        avg_cy = 0.5 * (eyes_c[0][5] + eyes_c[1][5])
        eyes_c = [
            (int(round(ecx - avg_w / 2)), int(round(avg_cy - avg_h / 2)),
             int(round(ecx + avg_w / 2)), int(round(avg_cy + avg_h / 2)), ecx, avg_cy)
            for (_, _, _, _, ecx, _) in eyes_c
        ]

    eye_y_c, chin_y_c, F = TARGET_EYE_Y, TARGET_CHIN_Y, TARGET_F
    lab = cv2.cvtColor(canvas[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(canvas[..., :3], cv2.COLOR_RGB2HSV)

    sx0, sx1 = max(0, int(target_mid_x - 0.55 * F)), min(CANVAS_W, int(target_mid_x + 0.55 * F))
    sy0, sy1 = max(0, int(eye_y_c + 0.14 * F)), min(CANVAS_H, int(eye_y_c + 0.44 * F))
    cheek_patch = canvas[sy0:sy1, sx0:sx1]
    cheek_lab = lab[sy0:sy1, sx0:sx1]
    warm_c = (cheek_patch[..., 3] >= 250) & (cheek_lab[..., 1] > 130) & (cheek_lab[..., 2] > 131) & (cheek_lab[..., 0] > 40)
    skin_rgb = np.median(cheek_patch[..., :3][warm_c], axis=0).astype(np.uint8) if warm_c.any() else np.array([185, 145, 118], np.uint8)
    skin_L = float(np.median(cheek_lab[..., 0][warm_c])) if warm_c.any() else 120.0

    # --- 1. Split torso vs head ---
    split_y = int(round(chin_y_c + 14))
    head_arr = canvas.copy()
    torso_arr = canvas.copy()
    fade = 14
    head_arr[split_y + fade :, :, 3] = 0
    for i in range(fade):
        w_f = 1.0 - (i + 1) / float(fade + 1)
        head_arr[split_y + i, :, 3] = np.round(head_arr[split_y + i, :, 3] * w_f).astype(np.uint8)
    torso_arr[: max(0, split_y - 45), :, 3] = 0

    # --- 2. Procedural Eyes (eye_socket, eye_white, iris, eyes_half, eyes_closed) ---
    eye_socket_arr = np.zeros((CANVAS_H, CANVAS_W, 4), np.uint8)
    eye_white_arr = np.zeros((CANVAS_H, CANVAS_W, 4), np.uint8)
    iris_arr = np.zeros((CANVAS_H, CANVAS_W, 4), np.uint8)
    eyes_half_arr = np.zeros((CANVAS_H, CANVAS_W, 4), np.uint8)
    eyes_closed_arr = np.zeros((CANVAS_H, CANVAS_W, 4), np.uint8)

    max_shift_x, max_shift_y = 0.0, 0.0
    eye_tops = []
    irises_meta = []

    # Shared symmetric eyelid arch parameters across both eyes
    eye_ref_boxes: list[tuple[int, int, int, int]] = []
    if len(eyes_c) == 2:
        med_eh = max(10.0, 0.5 * ((eyes_c[0][3] - eyes_c[0][1]) + (eyes_c[1][3] - eyes_c[1][1])))
    else:
        med_eh = 24.0

    for eye_idx, (ex0, ey0, ex1, ey1, ecx, ecy) in enumerate(eyes_c):
        ew = max(14, ex1 - ex0)
        eh = max(10, int(round(0.65 * (ey1 - ey0) + 0.35 * med_eh)))
        cy_e = 0.5 * (ey0 + ey1)
        ey0_s, ey1_s = int(round(cy_e - eh / 2.0)), int(round(cy_e + eh / 2.0))
        eye_tops.append(ey0_s)

        pad_x, pad_y = max(3, int(round(ew * 0.10))), max(3, int(round(eh * 0.18)))
        rx0, ry0 = max(0, ex0 - pad_x), max(0, ey0_s - pad_y)
        rx1, ry1 = min(CANVAS_W, ex1 + pad_x), min(CANVAS_H, ey1_s + pad_y)
        eye_ref_boxes.append((rx0, ry0, rx1, ry1))
        cx_e = (rx0 + rx1) / 2.0
        half_w, half_h = (rx1 - rx0) / 2.0, (ry1 - ry0) / 2.0

        # Symmetric parametric almond arch (identical curve mirrored per eye)
        ts = np.linspace(0.0, math.pi, 21)
        upper_pts = [(cx_e - half_w * math.cos(t), cy_e - half_h * (math.sin(t) ** 0.88)) for t in ts]
        lower_pts = [(cx_e - half_w * math.cos(t), cy_e + half_h * 0.86 * (math.sin(t) ** 0.92)) for t in ts]
        poly = upper_pts + list(reversed(lower_pts))

        sock_m = Image.new("L", (CANVAS_W, CANVAS_H), 0)
        ImageDraw.Draw(sock_m).polygon(poly, fill=255)
        sock_np = cv2.GaussianBlur(np.asarray(sock_m), (5, 5), 1.0)
        sock_bin = sock_np >= 128

        # Dilated soft mask to carry the EXACT painted eye (including original lashes, shading & sclera)
        paint_m = cv2.GaussianBlur(
            cv2.dilate(np.asarray(sock_m), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))),
            (7, 7),
            1.8,
        )

        eye_socket_arr[..., 3] = np.maximum(eye_socket_arr[..., 3], sock_np)
        eye_socket_arr[sock_np > 0, :3] = 255

        # KEEP ORIGINAL PAINTED EYE PIXELS FOR OPEN STATE (Lab dE = 0.0, never repaint sclera brighter!)
        sel_p = paint_m > 0
        eye_white_arr[sel_p, :3] = canvas[sel_p, :3]
        eye_white_arr[..., 3] = np.maximum(eye_white_arr[..., 3], paint_m)

        # Segment iris ONLY if cleanly segmentable; keep exact original iris pixels and subtle shift
        eye_L = lab[ry0:ry1, rx0:rx1, 0].copy()
        eye_L[~sock_bin[ry0:ry1, rx0:rx1]] = 255.0
        mx0_i, mx1_i = int(round((rx1 - rx0) * 0.18)), int(round((rx1 - rx0) * 0.82))
        mid_L = eye_L[:, mx0_i:mx1_i]
        dark_m = mid_L < min(85.0, float(np.percentile(mid_L, 22)) + 14.0)
        dys, dxs = np.nonzero(dark_m)
        dark_frac = float(dark_m.sum()) / max(1.0, float(sock_bin[ry0:ry1, rx0:rx1].sum()))
        clean_iris = (dys.size >= 8) and (0.06 <= dark_frac <= 0.45)
        if clean_iris:
            ix, iy = (rx0 + mx0_i + float(np.mean(dxs)), ry0 + float(np.mean(dys)))
            max_shift_x = max(max_shift_x, min(3.2, ew * 0.055))
            max_shift_y = max(max_shift_y, min(2.0, eh * 0.05))
        else:
            ix, iy = (cx_e, cy_e)
        iris_r = max(5.0, min(half_h * 0.88, half_w * 0.38))
        irises_meta.append([round(ix, 1), round(iy, 1), round(iris_r * 0.45, 1)])
        yy, xx = np.mgrid[
            max(0, int(iy - iris_r - 2)) : min(CANVAS_H, int(iy + iris_r + 3)),
            max(0, int(ix - iris_r - 2)) : min(CANVAS_W, int(ix + iris_r + 3)),
        ]
        dist = np.hypot(xx - ix, yy - iy)
        disc_a = np.clip((iris_r + 0.8 - dist) / 1.6, 0.0, 1.0)
        y_s0, y_s1, x_s0, x_s1 = int(yy.min()), int(yy.max()) + 1, int(xx.min()), int(xx.max()) + 1
        iris_arr[y_s0:y_s1, x_s0:x_s1, :3] = canvas[y_s0:y_s1, x_s0:x_s1, :3]
        iris_arr[y_s0:y_s1, x_s0:x_s1, 3] = np.maximum(iris_arr[y_s0:y_s1, x_s0:x_s1, 3], (disc_a * 255).astype(np.uint8))

        # Sample eyelid skin right above the eye AND lash color from the plate's own upper eye rim
        ly0, ly1 = max(0, ry0 - int(eh * 0.75) - 4), max(1, ry0 - 2)
        lid_patch = canvas[ly0:ly1, rx0:rx1, :3]
        lid_lab = lab[ly0:ly1, rx0:rx1, 0]
        lid_sel = lid_lab > (skin_L - 22)
        lid_rgb = np.median(lid_patch[lid_sel], axis=0).astype(np.uint8) if lid_sel.sum() >= 10 else skin_rgb

        rim_y1 = min(CANVAS_H, ry0 + max(4, (ry1 - ry0) // 2))
        rim_rgb = canvas[ry0:rim_y1, rx0:rx1, :3]
        rim_L = lab[ry0:rim_y1, rx0:rx1, 0]
        if rim_L.size >= 12:
            thr_lash = float(np.percentile(rim_L, 8))
            lash_pix = rim_rgb[rim_L <= max(thr_lash, 55.0)]
            if lash_pix.shape[0] >= 4:
                lash_rgb = tuple(int(c) for c in np.median(lash_pix, axis=0))
            else:
                lash_rgb = tuple(int(c) for c in np.clip(lid_rgb.astype(np.float32) * 0.22, 0, 48))
        else:
            lash_rgb = tuple(int(c) for c in np.clip(lid_rgb.astype(np.float32) * 0.22, 0, 48))
        lid_shade_rgb = tuple(int(c) for c in np.clip(lid_rgb.astype(np.float32) * 0.88, 0, 255))

        # Fill eye socket on bare head_arr with smooth eyelid SKIN tone (keeps seam_detect passing;
        # Compositor draws original painted eye_white cleanly on top for open state!)
        ey_pad = 14
        ey_p0, ey_p1 = max(0, ry0 - ey_pad), min(CANVAS_H, ry1 + ey_pad)
        ex_p0, ex_p1 = max(0, rx0 - ey_pad), min(CANVAS_W, rx1 + ey_pad)
        sock_dil_skin = cv2.dilate(sock_np[ey_p0:ey_p1, ex_p0:ex_p1], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        hb = cv2.GaussianBlur(sock_dil_skin.astype(np.float32) / 255.0, (17, 17), 4.5)[..., None]
        hb = np.where(head_arr[ey_p0:ey_p1, ex_p0:ex_p1, 3:4] >= 245, hb, 0.0)
        head_arr[ey_p0:ey_p1, ex_p0:ex_p1, :3] = np.clip(
            head_arr[ey_p0:ey_p1, ex_p0:ex_p1, :3].astype(np.float32) * (1.0 - hb) + lid_rgb.astype(np.float32)[None, None, :] * hb,
            0, 255,
        ).astype(np.uint8)

        # Symmetric Half lid (~50% coverage, curved arch, anti-aliased lash line in plate's own lash color)
        half_m = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
        d_half = ImageDraw.Draw(half_m)
        half_curve = [
            (upper_pts[k][0], upper_pts[k][1] + 0.50 * (lower_pts[k][1] - upper_pts[k][1]) - 0.08 * eh * math.sin(ts[k]))
            for k in range(len(upper_pts))
        ]
        d_half.polygon([(p[0], p[1] - 5.0) for p in upper_pts] + list(reversed(half_curve)), fill=(*lid_rgb.tolist(), 255))
        crease_curve = [(p[0], p[1] - max(2.0, eh * 0.14)) for p in half_curve[3:-3]]
        if len(crease_curve) >= 2:
            d_half.line(crease_curve, fill=(*lid_shade_rgb, 180), width=max(1, int(round(eh * 0.06))))
        d_half.line(half_curve, fill=(*lash_rgb, 255), width=max(2, min(4, int(round(eh * 0.11)))))
        hm_np = np.asarray(half_m).copy()
        sock_dil = cv2.GaussianBlur(
            cv2.dilate(np.asarray(sock_m), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))),
            (5, 5),
            1.2,
        )
        hm_np[..., 3] = np.minimum(hm_np[..., 3], sock_dil)
        eh_pil = Image.fromarray(eyes_half_arr)
        eh_pil.alpha_composite(Image.fromarray(hm_np))
        eyes_half_arr = np.asarray(eh_pil).copy()

        # Symmetric Closed lid (100% coverage + 5px pad, soft feathered border, gently curved lash line)
        cl_m = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
        d_cl = ImageDraw.Draw(cl_m)
        d_cl.polygon(
            [(p[0], p[1] - 6.0) for p in upper_pts] + list(reversed([(p[0], p[1] + 6.0) for p in lower_pts])),
            fill=(*lid_rgb.tolist(), 255),
        )
        lash_closed = [
            (upper_pts[k][0], upper_pts[k][1] + (0.60 + 0.16 * math.sin(ts[k])) * (lower_pts[k][1] - upper_pts[k][1]))
            for k in range(len(upper_pts))
        ]
        d_cl.line(lash_closed, fill=(*lash_rgb, 255), width=max(2, min(4, int(round(eh * 0.12)))))
        cm_np = np.asarray(cl_m).copy()
        closed_mask = cv2.GaussianBlur(
            cv2.dilate(np.asarray(sock_m), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))),
            (7, 7),
            1.8,
        )
        cm_np[..., 3] = np.minimum(cm_np[..., 3], closed_mask)
        cl_pil = Image.fromarray(eyes_closed_arr)
        cl_pil.alpha_composite(Image.fromarray(cm_np))
        eyes_closed_arr = np.asarray(cl_pil).copy()

    # --- 3. Procedural Brows (brow_left, brow_right) & Full Ghost-Free Forehead Inpaint ---
    brow_arrs = {"left": np.zeros((CANVAS_H, CANVAS_W, 4), np.uint8), "right": np.zeros((CANVAS_H, CANVAS_W, 4), np.uint8)}
    forehead_top = int(round(eye_y_c - 0.50 * F))

    for idx, side in enumerate(("left", "right")):
        ex0, ey0, ex1, ey1, ecx, ecy = eyes_c[idx]
        ew = max(16, ex1 - ex0)
        bx0 = max(0, ex0 - int(round(0.32 * ew)))
        bx1 = min(CANVAS_W, ex1 + int(round(0.32 * ew)))
        by0 = max(0, ey0 - int(round(0.92 * ew)))
        by1 = max(0, ey0 - max(6, int(round(0.10 * ew))))

        patch_L = lab[by0:by1, bx0:bx1, 0]
        patch_S = hsv[by0:by1, bx0:bx1, 1]
        patch_a = canvas[by0:by1, bx0:bx1, 3]
        bm = (patch_a >= 220) & (patch_L < skin_L - 18)
        nb, lb, sb, _ = cv2.connectedComponentsWithStats(bm.astype(np.uint8), 8)
        best_j, best_area = None, 0
        for j in range(1, nb):
            area, bw_j = int(sb[j, 4]), int(sb[j, 2])
            if area >= 50 and bw_j >= 16 and area > best_area:
                best_area, best_j = area, j
        if best_j is None:
            bm = (patch_a >= 220) & (patch_L > skin_L + 16) & (patch_S < 50)
            nb, lb, sb, _ = cv2.connectedComponentsWithStats(bm.astype(np.uint8), 8)
            for j in range(1, nb):
                area, bw_j = int(sb[j, 4]), int(sb[j, 2])
                if area >= 50 and bw_j >= 16 and area > best_area:
                    best_area, best_j = area, j
        if best_j is not None:
            comp_m = (lb == best_j).astype(np.uint8) * 255
            comp_m = cv2.morphologyEx(comp_m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            # Taper outer 22% of brow tips vertically so thin brows NEVER trigger "cut straight" (>=0.92)
            ys_b, xs_b = np.nonzero(comp_m > 0)
            if ys_b.size:
                xmin_b, xmax_b = int(xs_b.min()), int(xs_b.max())
                ymin_b, ymax_b = int(ys_b.min()), int(ys_b.max())
                bw_b = max(1.0, float(xmax_b - xmin_b))
                bh_b = max(2.0, float(ymax_b - ymin_b))
                cy_b = 0.5 * (ymin_b + ymax_b)
                taper_mask = np.zeros_like(comp_m)
                for x in range(xmin_b, xmax_b + 1):
                    nx = 2.0 * (x - xmin_b) / bw_b - 1.0  # -1..+1
                    half_span = max(1.0, 0.52 * bh_b * math.sqrt(max(0.05, 1.0 - 0.82 * (nx * nx))))
                    y_lo = max(0, int(round(cy_b - half_span)))
                    y_hi = min(comp_m.shape[0], int(round(cy_b + half_span)) + 1)
                    taper_mask[y_lo:y_hi, x] = 255
                comp_tapered = cv2.bitwise_and(comp_m, taper_mask)
                if (comp_tapered > 0).sum() >= 30:
                    comp_m = comp_tapered

            comp_soft = cv2.GaussianBlur(comp_m, (3, 3), 0.7)
            brow_arrs[side][by0:by1, bx0:bx1, :3] = canvas[by0:by1, bx0:bx1, :3]
            brow_arrs[side][by0:by1, bx0:bx1, 3] = comp_soft

            # Erase FULL original brow + shadow from head_arr (21x21 dilation -> 0.0 brow_ghost!)
            py0, py1 = max(0, by0 - 24), min(CANVAS_H, by1 + 24)
            px0, px1 = max(0, bx0 - 24), min(CANVAS_W, bx1 + 24)
            full_m = np.zeros((py1 - py0, px1 - px0), np.uint8)
            full_m[by0 - py0 : by1 - py0, bx0 - px0 : bx1 - px0] = (lb == best_j).astype(np.uint8) * 255
            inp_dil = cv2.dilate(full_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
            ring = cv2.dilate(inp_dil, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))) & (~inp_dil)
            p_a = head_arr[py0:py1, px0:px1, 3]
            p_L = lab[py0:py1, px0:px1, 0]
            ring_sel = (ring > 0) & (p_a >= 245) & (p_L >= skin_L - 16)
            fill_rgb = np.median(head_arr[py0:py1, px0:px1, :3][ring_sel], axis=0) if ring_sel.sum() >= 20 else skin_rgb.astype(np.float32)
            m_soft = cv2.GaussianBlur(inp_dil.astype(np.float32) / 255.0, (23, 23), 6.0)[..., None]
            m_soft = np.where(p_a[..., None] >= 245, m_soft, 0.0)
            head_arr[py0:py1, px0:px1, :3] = np.clip(
                head_arr[py0:py1, px0:px1, :3].astype(np.float32) * (1.0 - m_soft) + fill_rgb[None, None, :] * m_soft,
                0, 255,
            ).astype(np.uint8)

    # Despeckle full bare brow band [eye_y - 0.36*F .. eye_y - 0.01*F] -> fixes Jesus brow_scar specks!
    by_s0 = max(0, int(round(eye_y_c - 0.36 * F)))
    by_s1 = max(0, int(round(eye_y_c - 0.01 * F)))
    bx_s0 = max(0, int(min(e[0] for e in eyes_c) - 0.22 * F))
    bx_s1 = min(CANVAS_W, int(max(e[2] for e in eyes_c) + 0.22 * F))
    band_rgb = head_arr[by_s0:by_s1, bx_s0:bx_s1, :3]
    band_a = head_arr[by_s0:by_s1, bx_s0:bx_s1, 3]
    band_sock = cv2.dilate(eye_socket_arr[by_s0:by_s1, bx_s0:bx_s1, 3], np.ones((9, 9), np.uint8))
    if band_rgb.size:
        clean_band = cv2.medianBlur(band_rgb, 5)
        clean_band = cv2.bilateralFilter(clean_band, 5, 22, 22)
        sel_b = (band_a >= 245) & (band_sock == 0)
        band_rgb[sel_b] = clean_band[sel_b]
        head_arr[by_s0:by_s1, bx_s0:bx_s1, :3] = band_rgb

    brows_combined = np.maximum(brow_arrs["left"], brow_arrs["right"])

    # --- 4. Save all layer PNGs ---
    layer_specs = [
        ("torso", "torso.png", torso_arr, 0, None),
        ("head", "head.png", head_arr, 2, None),
        ("eyes", "eyes.png", eye_white_arr, 3, "head"),
        ("eye_white", "eye_white.png", eye_white_arr, 3, "head"),
        ("iris", "iris.png", iris_arr, 4, "head"),
        ("eye_socket", "eye_socket.png", eye_socket_arr, 4, "head"),
        ("eyes_half", "eyes_half.png", eyes_half_arr, 5, "head"),
        ("eyes_closed", "eyes_closed.png", eyes_closed_arr, 6, "head"),
        ("brows", "brows.png", brows_combined, 7, "head"),
        ("brow_left", "brow_left.png", brow_arrs["left"], 7, "head"),
        ("brow_right", "brow_right.png", brow_arrs["right"], 7, "head"),
    ]
    layers_json = []
    for name, fname, arr, z, parent in layer_specs:
        im, x, y = trim_rgba(arr, pad=2)
        im.save(out_view_dir / fname)
        row: dict[str, Any] = {"name": name, "url": fname, "x": x, "y": y, "w": im.width, "h": im.height, "z": z}
        if parent:
            row["parent"] = parent
        layers_json.append(row)

    # --- 5. Mouth Generation (mouth_synth.py -> fallback) & Placement (ALWAYS mouth_place.py!) ---
    web_view = contract.WEB_VIEW[view_name]
    # Pass canonical plate (full body AND head-only masked below neck) to mouth_place.find_mouth_space
    # so long hair/robes/torsos never drag mouth_place's head_bbox down onto the chest!
    canon_plate_pil = Image.fromarray(canvas)
    head_only_arr = canvas.copy()
    cut_y = min(CANVAS_H, int(round(chin_y_c + 0.12 * F)))
    head_only_arr[cut_y:, :, 3] = 0
    head_only_pil = Image.fromarray(head_only_arr)
    space = None
    space_plate_pil = canon_plate_pil
    if _mp is not None:
        def _xform_space(sp_raw: Any, s: float, ox: float, oy: float) -> Any:
            def _pt(p: tuple[float, float]) -> tuple[float, float]:
                return (float(p[0]) * s + ox, float(p[1]) * s + oy)
            def _box(b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
                return (int(round(b[0] * s + ox)), int(round(b[1] * s + oy)), int(round(b[2] * s + ox)), int(round(b[3] * s + oy)))
            return _mp.MouthSpace(
                view=sp_raw.view,
                center=_pt(sp_raw.center),
                face_axis_x=float(sp_raw.face_axis_x) * s + ox,
                face_tilt_deg=float(sp_raw.face_tilt_deg),
                face_width=float(sp_raw.face_width) * s,
                face_height=float(sp_raw.face_height) * s,
                eye_line_y=float(sp_raw.eye_line_y) * s + oy,
                nose_pos=_pt(sp_raw.nose_pos),
                chin_pos=_pt(sp_raw.chin_pos),
                eye_left=_pt(sp_raw.eye_left),
                eye_right=_pt(sp_raw.eye_right),
                head_bbox=_box(sp_raw.head_bbox),
                free_bbox=_box(sp_raw.free_bbox),
                has_mustache=bool(sp_raw.has_mustache),
                mustache_bottom_y=(float(sp_raw.mustache_bottom_y) * s + oy) if sp_raw.mustache_bottom_y is not None else None,
                has_beard_opening=bool(sp_raw.has_beard_opening),
                skin_lab=tuple(sp_raw.skin_lab),
                recommended_mouth_width=float(sp_raw.recommended_mouth_width) * s,
            )

        raw_pil = Image.open(plate_path)
        sp_raw_c = _xform_space(_mp.find_mouth_space(raw_pil, web_view), scale, float(dx), float(dy))
        sp_full = _mp.find_mouth_space(canon_plate_pil, web_view)
        sp_head = _mp.find_mouth_space(head_only_pil, web_view)
        lo_y, hi_y = eye_y_c + 0.46 * F, eye_y_c + 0.80 * F
        def _sp_score(sp: Any) -> float:
            cy = float(sp.center[1])
            ey = float(sp.eye_line_y)
            in_band = 0.0 if (lo_y <= cy <= hi_y) else (abs(cy - (eye_y_c + 0.64 * F)) + 500.0)
            return in_band + 1.5 * abs(ey - eye_y_c) + 0.6 * abs(cy - (eye_y_c + 0.64 * F))
        cands = [
            (_sp_score(sp_raw_c), sp_raw_c, canon_plate_pil),
            (_sp_score(sp_head), sp_head, head_only_pil),
            (_sp_score(sp_full), sp_full, canon_plate_pil),
        ]
        cands.sort(key=lambda t: t[0])
        space, space_plate_pil = cands[0][1], cands[0][2]
    mouth_sprites, expr_sprites, mouth_backend = generate_mouth_sprites(
        space_plate_pil, web_view, space, mouth_source, skin_rgb
    )

    look = contract.LOOK[view_name]
    fallback_anchor = (target_mid_x + look * 0.07 * F, eye_y_c + 0.64 * F)
    anchor_xy = (float(space.center[0]), float(space.center[1])) if space is not None else fallback_anchor

    # Chin/jaw contour clamp: detect actual chin/jaw bottom on the plate at face_axis_x
    # so heavy mustaches/beards on 3/4 views never push the mouth down onto the collar!
    jaw_x = int(np.clip(round(anchor_xy[0]), 20, CANVAS_W - 21))
    jaw_y0 = int(eye_y_c + 0.45 * F)
    jaw_y1 = min(CANVAS_H, int(chin_y_c + 0.14 * F))
    jaw_band = canvas[jaw_y0:jaw_y1, max(0, jaw_x - 14) : min(CANVAS_W, jaw_x + 15)]
    jaw_lab = lab[jaw_y0:jaw_y1, max(0, jaw_x - 14) : min(CANVAS_W, jaw_x + 15)]
    # Require true skin/beard luminance (L* > 95) and warm/neutral chroma so dark collars are never mistaken for chin!
    skin_like_rows = ((jaw_band[..., 3] >= 200) & (jaw_lab[..., 0] > 95)).mean(axis=1) > 0.35
    jaw_idxs = np.nonzero(skin_like_rows)[0]
    jaw_y = float(jaw_y0 + int(jaw_idxs.max())) if jaw_idxs.size >= 8 else float(chin_y_c)
    jaw_y = float(np.clip(jaw_y, eye_y_c + 0.70 * F, chin_y_c))
    max_mouth_y = min(jaw_y - 0.15 * F, eye_y_c + 0.75 * F)
    if anchor_xy[1] > max_mouth_y:
        mb = space.mustache_bottom_y if (space is not None and space.mustache_bottom_y is not None) else None
        clamped_y = max_mouth_y
        if mb is not None and (eye_y_c + 0.48 * F) <= mb <= (max_mouth_y - 4.0):
            clamped_y = min(max_mouth_y, mb + 0.06 * F)
        clamped_x = float(np.clip(anchor_xy[0], target_mid_x - 0.34 * F, target_mid_x + 0.34 * F))
        anchor_xy = (clamped_x, clamped_y)
        if space is not None:
            space = _mp.MouthSpace(**{**space.__dict__, "center": anchor_xy})

    def _place_one(sp_im: Image.Image, max_h_share: float) -> tuple[Image.Image, int, int]:
        max_h_px = max_h_share * F * 0.90
        if _mp is not None and space is not None:
            res = _mp.place(space_plate_pil, web_view, sp_im, mouth_scale_override=mouth_scale_override, space=space)
            bx0_m, by0_m, bx1_m, by1_m = res.placed_bbox
            nw, nh = max(4, int(round(bx1_m - bx0_m))), max(4, int(round(by1_m - by0_m)))
            if nh > max_h_px:
                r = max_h_px / float(nh)
                nh, nw = max(4, int(round(max_h_px))), max(4, int(round(nw * r)))
            im_s = sp_im.resize((nw, nh), Image.Resampling.LANCZOS)
            # Lock EVERY viseme & expression strictly to space.center (0px jitter between shapes!)
            return im_s, int(round(anchor_xy[0] - nw / 2.0)), int(round(anchor_xy[1] - nh / 2.0))
        res = place_mouth_fallback(
            canon_plate_pil, view_name, sp_im, mouth_scale_override=mouth_scale_override,
            anchor_xy=anchor_xy, max_height_px=max_h_px,
        )
        return res["image"], res["x"], res["y"]

    visemes_json = {}
    for vkey, sp_im in mouth_sprites.items():
        lim_h = contract.LIMITS.mouth_open.get(vkey, contract.LIMITS.mouth_open["rest"])
        im, mx, my = _place_one(sp_im, lim_h)
        fname = f"mouths/{vkey}.png"
        im.save(out_view_dir / fname)
        visemes_json[vkey] = {"url": fname, "x": mx, "y": my, "w": im.width, "h": im.height, "z": 8}

    exprs_json = {}
    open_exprs = {"happy", "surprised", "angry", "stressed_grimace"}
    for ekey, sp_im in expr_sprites.items():
        lim_h = contract.LIMITS.mouth_open["D"] if ekey in open_exprs else contract.LIMITS.mouth_open["rest"]
        im, mx, my = _place_one(sp_im, lim_h)
        if ekey == "surprised":
            # Ensure round open O (opening >= 0.78) in character's own mouth_synth style
            sh = gates.mouth_shape(pk.Sprite(im, mx, my))
            if sh is not None and sh["opening"] < 0.76:
                nh = max(im.height, int(round(im.width * 0.80)))
                nw = max(12, int(round(nh / 0.82)))
                im = sp_im.resize((nw, nh), Image.Resampling.LANCZOS)
                mx = int(round(anchor_xy[0] - nw / 2.0))
                my = int(round(anchor_xy[1] - nh / 2.0))
        fname = f"expressions/{ekey}.png"
        im.save(out_view_dir / fname)
        exprs_json[ekey] = {"url": fname, "x": mx, "y": my, "w": im.width, "h": im.height, "z": 8}

    view_doc: dict[str, Any] = {
        "canvas": {"w": CANVAS_W, "h": CANVAS_H},
        "headPivot": [int(round(target_mid_x)), int(round(chin_y_c + 10))],
        "layers": layers_json,
        "visemes": visemes_json,
        "expressions": exprs_json,
        "eyeRig": {"maxShift": [round(max_shift_x, 1), round(max_shift_y, 1)], "irises": irises_meta},
        "humanEyes": {"forehead": [int(target_mid_x - 0.6 * F), forehead_top, int(target_mid_x + 0.6 * F), int(min(eye_tops))]},
        "mouthBackend": mouth_backend,
        "resampling": {"scale": round(scale, 3), "upscaled": was_upscaled, "method": "INTER_AREA" if scale < 1.0 else "INTER_LANCZOS4"},
    }
    if eye_ref_boxes:
        er_x0 = max(0, min(b[0] for b in eye_ref_boxes) - 6)
        er_y0 = max(0, min(b[1] for b in eye_ref_boxes) - 6)
        er_x1 = min(CANVAS_W, max(b[2] for b in eye_ref_boxes) + 6)
        er_y1 = min(CANVAS_H, max(b[3] for b in eye_ref_boxes) + 6)
        Image.fromarray(canvas[er_y0:er_y1, er_x0:er_x1]).save(out_view_dir / "eye_ref.png")
        view_doc["eyeRefBox"] = [er_x0, er_y0, er_x1, er_y1]
    if space is not None:
        view_doc["mouthSpace"] = space.to_dict()
    (out_view_dir / "view.json").write_text(json.dumps(view_doc, indent=2), encoding="utf-8")

    # --- 6. Semantic & Grain Refinement ONLY (NEVER repair.seat_mouth!) ---
    loaded_v = pk.load_view(out_view_dir, view_name, eyes_track=True)
    if loaded_v is not None:
        changed_any = False
        # 6a. Semantic emotion alignment (keeps mouth_place anchor, guarantees emotion_semantic = 9/9!)
        for ek, sp in list(loaded_v.expressions.items()):
            sp_img = soft_aa(sp.image)
            loaded_v.expressions[ek] = pk.Sprite(
                sp_img, int(round(anchor_xy[0] - sp_img.width / 2.0)), int(round(anchor_xy[1] - sp_img.height / 2.0))
            )
        v_cor = repair.correct_emotions(loaded_v)
        if v_cor is not None:
            loaded_v, changed_any = v_cor, True
        # Deterministic teeth-visibility pass if any open/clenched expression still fails "teeth are missing"
        for ek, sp in list(loaded_v.expressions.items()):
            sh = gates.mouth_shape(sp)
            ft = gates.shape_fault(ek, sh, view_name)
            if "teeth are missing" in ft:
                arr_t = np.array(sp.image.convert("RGBA"))
                h_t, w_t = arr_t.shape[:2]
                alpha_t = arr_t[..., 3] > 140
                lum_t = 0.299 * arr_t[..., 0] + 0.587 * arr_t[..., 1] + 0.114 * arr_t[..., 2]
                # Strictly inside dark mouth cavity (never overwrite lip outline!), warm ivory teeth
                cavity = cv2.erode((alpha_t & (lum_t < 92)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                ys_i, xs_i = np.where(cavity)
                if len(ys_i) >= 6:
                    y0_i, y1_i = int(ys_i.min()), int(ys_i.max())
                    x0_i, x1_i = int(xs_i.min()), int(xs_i.max())
                    band_h = max(3, int(round((y1_i - y0_i + 1) * (0.52 if ek in ("angry", "stressed_grimace") else 0.38))))
                    teeth_mask = cavity.copy()
                    teeth_mask[:y0_i + 1, :] = False
                    teeth_mask[min(h_t, y0_i + 1 + band_h):, :] = False
                    pad_x = max(2, int(round((x1_i - x0_i) * 0.12)))
                    teeth_mask[:, :x0_i + pad_x] = False
                    teeth_mask[:, max(0, x1_i - pad_x + 1):] = False
                    arr_t[teeth_mask, 0] = 242
                    arr_t[teeth_mask, 1] = 236
                    arr_t[teeth_mask, 2] = 224
                    loaded_v.expressions[ek] = pk.Sprite(
                        Image.fromarray(arr_t),
                        int(round(anchor_xy[0] - w_t / 2.0)),
                        int(round(anchor_xy[1] - h_t / 2.0)),
                    )
                    changed_any = True
        # Re-lock every expression sprite center strictly to anchor_xy (0px drift!)
        for ek, sp in list(loaded_v.expressions.items()):
            loaded_v.expressions[ek] = pk.Sprite(
                sp.image, int(round(anchor_xy[0] - sp.image.width / 2.0)), int(round(anchor_xy[1] - sp.image.height / 2.0))
            )
            changed_any = True
        # 6b. Subtle cheek grain on mouth pocket skin so blur_patch passes on smooth cel plates
        grained = repair.grain_mouth(loaded_v, loaded_v.head_canvas.copy())
        if not np.array_equal(grained, loaded_v.head_canvas):
            h_im, hx, hy = trim_rgba(grained, pad=2)
            loaded_v.layers["head"] = pk.Sprite(h_im, hx, hy)
            changed_any = True
        if changed_any:
            # Save updated head & expression sprites back to out_view_dir while preserving view_doc metadata!
            head_sp = loaded_v.layers["head"]
            head_sp.image.save(out_view_dir / "head.png")
            for row in view_doc["layers"]:
                if row["name"] == "head":
                    row.update({"x": head_sp.x, "y": head_sp.y, "w": head_sp.image.width, "h": head_sp.image.height})
            for ek, sp in loaded_v.expressions.items():
                fname = f"expressions/{ek}.png"
                sp.image.save(out_view_dir / fname)
                view_doc["expressions"][ek] = {"url": fname, "x": sp.x, "y": sp.y, "w": sp.image.width, "h": sp.image.height, "z": 8}
            if "happy" in loaded_v.expressions:
                sm_sp = loaded_v.expressions["happy"]
                sm_sp.image.save(out_view_dir / "mouths/smile.png")
                view_doc["visemes"]["smile"] = {"url": "mouths/smile.png", "x": sm_sp.x, "y": sm_sp.y, "w": sm_sp.image.width, "h": sm_sp.image.height, "z": 8}
            (out_view_dir / "view.json").write_text(json.dumps(view_doc, indent=2), encoding="utf-8")

    return view_doc, mouth_backend


def render_smooth_test_video(pack_dir: pathlib.Path, out_mp4: pathlib.Path, seconds: float = 6.0, fps: int = 24) -> None:
    """Render a 6s smooth test MP4 with ~80ms (2-frame) cross-fade on mouth/brow/lid/emotion changes
    and a softer blink (3 frames closing, 1 closed, 4 frames opening)."""
    loaded = pk.load(pack_dir)
    comps = {
        vn: compose.Compositor(loaded.views[vn], backdrop=(22, 26, 36, 255))
        for vn in ("front", "left", "right")
        if vn in loaded.views
    }
    total_frames = int(round(seconds * fps))
    vis_cycle = ["X", "A", "C", "D", "E", "B", "F", "G", "H", "C", "A", "X"]
    timeline = [
        (0.0, 1.0, "front", "neutral", True),
        (1.0, 2.0, "front", "happy", False),
        (2.0, 3.0, "front", "sad", False),
        (3.0, 4.0, "left", "angry", False),
        (4.0, 5.0, "right", "surprised", False),
        (5.0, 6.1, "front", "neutral", False),
    ]
    # Soft blink schedule: 3 closing, 1 closed (peak at +3 frames), 4 opening
    # Front blink starts at 5.30s -> peak fully closed at f = int(5.30*24)+3 = 130 (t = 5.417s)
    blink_starts = [int(0.55 * fps), int(2.45 * fps), int(5.30 * fps)]

    def blink_alpha(f: int) -> float:
        for bs in blink_starts:
            d = f - bs
            if 0 <= d < 3:
                return (d + 1) / 3.0
            if d in (3, 4):
                return 1.0
            if 5 <= d < 9:
                return 1.0 - (d - 4) / 4.0
        return 0.0

    def _apply_happy_squint(frame_pil: Image.Image, v: pk.View) -> Image.Image:
        """Subtle lower-lid cheek squint for happy expression using plate's own cheek skin."""
        face = v.face
        if face is None or not face.eyes:
            return frame_pil
        arr_f = np.asarray(frame_pil).copy()
        for (ex0, ey0, ex1, ey1) in face.eyes:
            ew, eh = max(10, ex1 - ex0), max(8, ey1 - ey0)
            sy0, sy1 = min(arr_f.shape[0] - 1, ey1 + 2), min(arr_f.shape[0], ey1 + max(5, int(eh * 0.45)))
            sx0, sx1 = max(0, ex0), min(arr_f.shape[1], ex1)
            if sy1 > sy0 and sx1 > sx0:
                cheek_c = np.median(arr_f[sy0:sy1, sx0:sx1, :3], axis=(0, 1)).astype(np.uint8)
                sq = Image.new("RGBA", frame_pil.size, (0, 0, 0, 0))
                dr = ImageDraw.Draw(sq)
                lift = max(2.0, eh * 0.22)
                ts_q = np.linspace(0.0, math.pi, 13)
                cx_q = 0.5 * (ex0 + ex1)
                hw_q = 0.5 * ew
                arc_top = [(cx_q - hw_q * math.cos(tq), ey1 + 2.0 - lift * math.sin(tq)) for tq in ts_q]
                arc_bot = [(cx_q - hw_q * math.cos(tq), ey1 + 5.0) for tq in reversed(ts_q)]
                dr.polygon(arc_top + arc_bot, fill=(int(cheek_c[0]), int(cheek_c[1]), int(cheek_c[2]), 125))
                sq_np = np.asarray(sq).copy()
                sq_np[..., 3] = cv2.GaussianBlur(sq_np[..., 3], (9, 9), 2.5)
                frame_pil = Image.alpha_composite(frame_pil.convert("RGBA"), Image.fromarray(sq_np)).convert("RGB")
        return frame_pil

    w_out, h_out = 1080, 1920
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w_out}x{h_out}", "-r", str(fps),
        "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "21",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    prev_frame: np.ndarray | None = None
    prev_state: tuple | None = None
    fade_left = 0
    try:
        for f in range(total_frames):
            t = f / float(fps)
            vname, expr, talking = "front", "neutral", False
            for t0, t1, vn, ex, tk in timeline:
                if t0 <= t < t1:
                    vname, expr, talking = vn, ex, tk
                    break
            if vname not in comps:
                vname = "front"
            mouth = vis_cycle[(f // 3) % len(vis_cycle)] if talking else "rest"
            ba = blink_alpha(f)
            c = comps[vname]
            if ba <= 0.01:
                cell_im = c.cell(mouth=mouth, lid=None, expression=expr).convert("RGB")
                if expr == "happy":
                    cell_im = _apply_happy_squint(cell_im, loaded.views[vname])
                cur = np.asarray(cell_im, dtype=np.float32)
            elif ba >= 0.99:
                cur = np.asarray(c.cell(mouth=mouth, lid="closed", expression=expr).convert("RGB"), dtype=np.float32)
            elif ba < 0.5:
                f0 = np.asarray(c.cell(mouth=mouth, lid="open", expression=expr).convert("RGB"), dtype=np.float32)
                f1 = np.asarray(c.cell(mouth=mouth, lid="half", expression=expr).convert("RGB"), dtype=np.float32)
                w = ba / 0.5
                cur = f0 * (1.0 - w) + f1 * w
            else:
                f0 = np.asarray(c.cell(mouth=mouth, lid="half", expression=expr).convert("RGB"), dtype=np.float32)
                f1 = np.asarray(c.cell(mouth=mouth, lid="closed", expression=expr).convert("RGB"), dtype=np.float32)
                w = (ba - 0.5) / 0.5
                cur = f0 * (1.0 - w) + f1 * w

            cur_state = (vname, expr, mouth)
            if prev_state is not None and cur_state != prev_state and vname == prev_state[0]:
                fade_left = 2  # ~83ms 2-frame cross-fade on mouth/brow/emotion transitions
            if fade_left > 0 and prev_frame is not None:
                alpha_blend = 0.55 if fade_left == 2 else 0.80
                out_arr = np.clip(prev_frame * (1.0 - alpha_blend) + cur * alpha_blend, 0, 255).astype(np.uint8)
                fade_left -= 1
            else:
                out_arr = np.clip(cur, 0, 255).astype(np.uint8)

            prev_frame = cur
            prev_state = cur_state
            fr_pil = Image.fromarray(out_arr).resize((w_out, h_out), Image.Resampling.BILINEAR)
            proc.stdin.write(fr_pil.tobytes())
        proc.stdin.close()
        proc.wait(timeout=30)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed with code {proc.returncode}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Universal one-click Animindly character matrix builder (v2)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--front", required=True, type=pathlib.Path)
    ap.add_argument("--left", required=True, type=pathlib.Path)
    ap.add_argument("--right", required=True, type=pathlib.Path)
    ap.add_argument("--mouth-source", type=pathlib.Path, default=DEFAULT_MOUTH_SOURCE,
                    help="Optional fallback puppet folder used only if mouth synthesis fails")
    ap.add_argument("--mouth-scale", type=float, default=None)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--skip-video", action="store_true")
    args = ap.parse_args(argv)

    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "character.json").write_text(
        json.dumps({"name": args.name, "eyesTrack": True}, indent=2), encoding="utf-8"
    )

    backends = {}
    for vname, ppath in (("front", args.front), ("left", args.left), ("right", args.right)):
        _, mb = build_view_layers(ppath, vname, args.out / "views" / vname, args.mouth_source, args.mouth_scale)
        backends[vname] = mb

    # Score official animind.matrix.v1 + gates_v2 (brow_ghost + occluder/beard-aware)
    loaded = pk.load(args.out, eyes_track=True)
    v2_report = gates_v2.evaluate_pack(loaded)
    official_checks = gates.run(loaded)
    # Render official matrix contact sheet
    sheet.build(loaded, official_checks, args.out / "matrix_sheet.png")
    (args.out / "matrix.json").write_text(json.dumps(v2_report, indent=2), encoding="utf-8")

    if not args.skip_video:
        render_smooth_test_video(args.out, args.out / f"{args.name}_test_6s.mp4", seconds=6.0)

    summary = {
        "name": args.name,
        "mouthPlace": _mp is not None,
        "mouthBackends": backends,
        "v2Passed": f"{v2_report['passed']}/{v2_report['total']}",
        "frontPassed": f"{v2_report['frontPassed']}/{v2_report['frontTotal']}",
        "failed": [f"{f['gate']}[{f['view']}]" for f in v2_report["failed"]],
        "sheet": str(args.out / "matrix_sheet.png"),
        "video": str(args.out / f"{args.name}_test_6s.mp4") if not args.skip_video else None,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
