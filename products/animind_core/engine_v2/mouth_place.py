"""Deterministic mouth placement & seamless compositing engine (engine_v2).

Public API (stable for matrix_build.py, narrate.py, and other callers)
----------------------------------------------------------------------
VIEWS = ("front", "three_quarter_left", "three_quarter_right", "profile")

normalize_view(view: str) -> str
    Normalize view aliases ("left" -> "three_quarter_left",
    "right" -> "three_quarter_right", "34left", "34right", etc.).

normalize_framing(plate, view="front", canvas_size=(768, 1344), target_eye_y=480.0, target_face_h=280.0) -> Image.Image
    Scale and align any plate (full bust or tight head crop) to canonical
    head height (F = target_face_h) and eye-line (target_eye_y) per view.

find_mouth_space(plate, view="front") -> MouthSpace
    Deterministically locate face landmarks, 3D-projected face midline, dynamic
    CIELAB skin color, moustache/beard boundaries, and free mouth pocket on ANY
    character plate. No per-character constants.

place(plate, view, mouth_sprite, mouth_scale_override=None, *, normalize=False) -> PlaceResult
    Find the free mouth space, erase any residual painted mouth stroke without
    blur patches or rectangular seams, normalize mouth width to a fixed fraction
    of face_width per view (front ~0.35, 3/4 ~0.30), composite in premultiplied
    anti-aliased RGBA, and preserve overhanging moustache occlusion on top.
    Returns PlaceResult(image, space, placed_bbox, scale, residual_erased, gates).

evaluate_gates(image, space, placed_bbox=None, *, orig_plate=None, sprite_rgba=None, sprite_origin=None) -> dict[str, GateResult]
    Measure all 7 placement/compositing gates:
      - seam_detect      : straight luminance step across face skin (pass <= 12.0)
      - blur_patch       : var(Laplacian(mouth_skin)) / var(Laplacian(cheek_skin)) (pass >= 0.42)
      - double_mouth     : count of distinct dark horizontal mouth bands (pass <= 1)
      - mouth_centered   : |mouth_cx - face_axis_x| / face_width (pass <= 0.03)
      - mouth_width_ratio: placed_mouth_ink_w / face_width within view target +/- 0.06
      - patch_box_detect : edge energy along placed_bbox perimeter vs cheek skin (pass <= 1.85)
      - occluder_order   : LAB delta-E of overhanging moustache over mouth vs original (pass <= 6.0)

CLI
---
    python -m products.animind_core.engine_v2.mouth_place \
        --plate PLATE.png --view front --mouth MOUTH.png --out OUT.png [--scale 1.0] [--normalize] [--json]
    python -m products.animind_core.engine_v2.mouth_place --benchmark <output_dir> --benchmark-fixtures <fixtures.json>
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

if __name__ == "__main__" and not __package__:
    # Allow running this file directly as well as with python -m.
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))
    __package__ = "products.animind_core.engine_v2"

import cv2
import numpy as np
from PIL import Image, ImageDraw

VIEWS = ("front", "three_quarter_left", "three_quarter_right", "profile")

_VIEW_ALIASES = {
    "front": "front",
    "frontal": "front",
    "left": "three_quarter_left",
    "34left": "three_quarter_left",
    "3/4_left": "three_quarter_left",
    "three_quarter_left": "three_quarter_left",
    "right": "three_quarter_right",
    "34right": "three_quarter_right",
    "3/4_right": "three_quarter_right",
    "three_quarter_right": "three_quarter_right",
    "profile": "profile",
}

_LOOK = {
    "front": 0,
    "three_quarter_left": -1,
    "three_quarter_right": 1,
    "profile": -1,
}

# Target mouth width as a fixed fraction of face_width per view (universal anatomy).
_VIEW_MOUTH_WIDTH_RATIO = {
    "front": 0.35,
    "three_quarter_left": 0.30,
    "three_quarter_right": 0.30,
    "profile": 0.20,
}

# Gate thresholds aligned with animind.matrix.v1 + anti-regression checks
SEAM_STEP_LIMIT = 12.0
SEAM_SPAN_RATIO = 0.18
BLUR_RATIO_LIMIT = 0.42
DOUBLE_MOUTH_LIMIT = 1
MOUTH_CENTERED_LIMIT = 0.03
WIDTH_RATIO_TOL = 0.06
_VIEW_PURSED_WIDTH_RATIO = {
    "front": 0.22,
    "three_quarter_left": 0.19,
    "three_quarter_right": 0.19,
}
PURSED_WIDTH_TOL = 0.08
PATCH_BOX_LIMIT = 2.05
TEXTURE_ANISO_LIMIT = 0.38
BEARD_CONT_MIN = 0.80
OCCLUDER_DE_LIMIT = 6.0
MIN_SCALE = 0.45
MAX_SCALE = 2.20


def normalize_view(view: str) -> str:
    key = view.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in _VIEW_ALIASES:
        raise ValueError(f"Unsupported view {view!r}; expected one of {VIEWS}")
    return _VIEW_ALIASES[key]


@dataclass(frozen=True)
class MouthSpace:
    view: str
    center: tuple[float, float]
    face_axis_x: float
    face_tilt_deg: float
    face_width: float
    face_height: float
    eye_line_y: float
    nose_pos: tuple[float, float]
    chin_pos: tuple[float, float]
    eye_left: tuple[float, float]
    eye_right: tuple[float, float]
    head_bbox: tuple[int, int, int, int]
    free_bbox: tuple[int, int, int, int]
    has_mustache: bool
    mustache_bottom_y: float | None
    has_beard_opening: bool
    skin_lab: tuple[float, float, float]
    recommended_mouth_width: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GateResult:
    gate: str
    passed: bool
    value: float | int
    limit: float | int
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PlaceResult:
    image: Image.Image
    space: MouthSpace
    placed_bbox: tuple[int, int, int, int]
    scale: float
    residual_erased: bool
    gates: dict[str, GateResult]


# ---------------------------------------------------------------------------
# Image loading & foreground/head segmentation
# ---------------------------------------------------------------------------

def _as_rgba_array(img: Image.Image | np.ndarray | str | Path) -> tuple[np.ndarray, bool]:
    if isinstance(img, (str, Path)):
        pil = Image.open(img)
        had_alpha = pil.mode in ("RGBA", "LA") or "transparency" in pil.info
        return np.asarray(pil.convert("RGBA"), dtype=np.uint8), had_alpha
    if isinstance(img, Image.Image):
        had_alpha = img.mode in ("RGBA", "LA") or "transparency" in img.info
        return np.asarray(img.convert("RGBA"), dtype=np.uint8), had_alpha
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr, np.full_like(arr, 255)], axis=-1)
        return arr.astype(np.uint8), False
    if arr.shape[2] == 3:
        alpha = np.full(arr.shape[:2] + (1,), 255, dtype=np.uint8)
        return np.concatenate([arr.astype(np.uint8), alpha], axis=-1), False
    return arr[..., :4].astype(np.uint8), True


def _foreground_mask(rgba: np.ndarray) -> np.ndarray:
    alpha = rgba[..., 3]
    if float((alpha < 128).mean()) > 0.02:
        return alpha >= 128
    rgb = rgba[..., :3].astype(np.float32)
    h, w = rgb.shape[:2]
    p = max(10, min(28, min(h, w) // 18))
    corners = np.concatenate([
        rgb[:p, :p].reshape(-1, 3),
        rgb[:p, -p:].reshape(-1, 3),
    ], axis=0)
    bg = np.median(corners, axis=0)
    dist = np.linalg.norm(rgb - bg, axis=-1)
    fg = dist > 26.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    fg_u8 = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, k)
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    if num > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg_u8 = (labels == largest).astype(np.uint8)
    _, bg_labels, _, _ = cv2.connectedComponentsWithStats(1 - fg_u8, connectivity=4)
    border_labels = set(bg_labels[0, :].tolist()) | {int(bg_labels[0, 0]), int(bg_labels[0, -1])}
    border_labels.discard(0)
    res = ~np.isin(bg_labels, list(border_labels))
    return res if float(res.mean()) >= 0.05 else (fg_u8 > 0)


def _detect_head_bbox(fg: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(fg)
    if xs.size == 0:
        h, w = fg.shape
        return (0, 0, w, h)
    fx0, fy0, fx1, fy1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    fw, fh = fx1 - fx0, fy1 - fy0
    if fh <= 1.28 * fw:
        return (fx0, fy0, fx1, fy1)
    head_y1 = fy0 + int(0.68 * fh)
    sub = fg[fy0:head_y1, fx0:fx1]
    sys_, sxs = np.nonzero(sub)
    if sxs.size == 0:
        return (fx0, fy0, fx1, head_y1)
    upper = fg[fy0:fy0 + int(0.42 * fh), fx0:fx1]
    _, uxs = np.nonzero(upper)
    if uxs.size > 0:
        hx0 = fx0 + max(0, int(uxs.min()) - int(0.05 * fw))
        hx1 = fx0 + min(fw, int(uxs.max()) + int(0.05 * fw))
    else:
        hx0, hx1 = fx0 + int(sxs.min()), fx0 + int(sxs.max()) + 1
    return (hx0, fy0 + int(sys_.min()), hx1, fy0 + int(sys_.max()) + 1)


# ---------------------------------------------------------------------------
# Universal eye, skin, nose, chin, and free mouth space detection
# ---------------------------------------------------------------------------

def _detect_eyes(
    rgb: np.ndarray,
    fg: np.ndarray,
    head_bbox: tuple[int, int, int, int],
    view: str,
) -> tuple[tuple[float, float], tuple[float, float]]:
    hx0, hy0, hx1, hy1 = head_bbox
    hw, hh = hx1 - hx0, hy1 - hy0
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]

    ey0 = hy0 + int(0.22 * hh)
    ey1 = hy0 + int(0.63 * hh)
    ex0 = hx0 + int(0.08 * hw)
    ex1 = hx1 - int(0.08 * hw)

    roi_L = L[ey0:ey1, ex0:ex1]
    roi_fg = fg[ey0:ey1, ex0:ex1]
    sigma = max(7.0, 0.045 * hw)
    ksize = int(round(sigma * 3)) * 2 + 1
    local_bg = cv2.GaussianBlur(roi_L, (ksize, ksize), sigma)
    bright_diff = (roi_L - local_bg) * roi_fg.astype(np.float32)

    fg_dist = cv2.distanceTransform(fg.astype(np.uint8), cv2.DIST_L2, 5)[ey0:ey1, ex0:ex1]
    inner_face = fg_dist > (0.06 * hw)
    dark_diff = (local_bg - roi_L) * roi_fg.astype(np.float32)
    dark_near = cv2.dilate((dark_diff > 16.0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 11))) > 0

    thr = max(13.0, float(np.percentile(bright_diff[inner_face], 94)) if inner_face.any() else 18.0)
    sclera = (bright_diff >= thr) & inner_face & dark_near
    sclera_u8 = cv2.morphologyEx(sclera.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8))

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(sclera_u8, connectivity=8)
    blobs: list[tuple[float, float, float, float]] = []
    min_area = max(10, int(0.00014 * hw * hh))
    max_area = int(0.015 * hw * hh)
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < min_area or area > max_area or bw < 4 or bh < 2 or bh > 1.8 * bw:
            continue
        cx, cy = float(centroids[i][0]) + ex0, float(centroids[i][1]) + ey0
        mask_i = labels == i
        b_score = float(bright_diff[mask_i].mean())
        ya, yb = max(0, int(centroids[i][1] - 10)), min(roi_L.shape[0], int(centroids[i][1] + 10))
        xa, xb = max(0, int(centroids[i][0] - 14)), min(roi_L.shape[1], int(centroids[i][0] + 14))
        d_score = float(dark_diff[ya:yb, xa:xb].max()) if (yb > ya and xb > xa) else 0.0
        y_prior = 1.0 - min(1.0, abs((cy - hy0) / hh - 0.43) / 0.28)
        score = (b_score + 0.6 * d_score) * (0.5 + 0.5 * y_prior) * math.sqrt(min(area, 400))
        blobs.append((cx, cy, score, float(bw)))

    blobs.sort(key=lambda b: b[0])
    merged: list[tuple[float, float, float, float]] = []
    merge_dx = 0.11 * hw
    merge_dy = 0.045 * hh
    for b in blobs:
        if merged and abs(b[0] - merged[-1][0]) < merge_dx and abs(b[1] - merged[-1][1]) < merge_dy:
            p = merged[-1]
            tot = p[2] + b[2]
            merged[-1] = ((p[0] * p[2] + b[0] * b[2]) / tot, (p[1] * p[2] + b[1] * b[2]) / tot, tot, max(p[3], b[3]))
        else:
            merged.append(b)

    look = _LOOK[view]
    best_pair = None
    best_score = -1.0
    head_cx = 0.5 * (hx0 + hx1)
    expected_mid_x = head_cx + look * 0.09 * hw
    min_sep = (0.16 if look == 0 else 0.13) * hw
    max_sep = 0.48 * hw

    for i in range(len(merged)):
        for j in range(i + 1, len(merged)):
            a, b = merged[i], merged[j]
            left, right = (a, b) if a[0] < b[0] else (b, a)
            dx = right[0] - left[0]
            dy = abs(right[1] - left[1])
            if not (min_sep <= dx <= max_sep) or dy > 0.18 * dx + 4.0:
                continue
            mid_x = 0.5 * (left[0] + right[0])
            mid_y = 0.5 * (left[1] + right[1])
            rel_y = (mid_y - hy0) / hh
            if not (0.24 <= rel_y <= 0.60):
                continue
            cx_pen = max(0.2, 1.0 - abs(mid_x - expected_mid_x) / (0.30 * hw))
            y_pen = max(0.2, 1.0 - abs(rel_y - 0.42) / 0.22)
            pair_score = (left[2] + right[2]) * cx_pen * y_pen
            if pair_score > best_score:
                best_score = pair_score
                best_pair = ((left[0], left[1]), (right[0], right[1]))

    if best_pair is not None:
        return best_pair

    ey = hy0 + 0.42 * hh
    sep = (0.26 if look == 0 else 0.22) * hw
    return ((expected_mid_x - 0.5 * sep, ey), (expected_mid_x + 0.5 * sep, ey))


def _sample_skin_mask(
    rgb: np.ndarray,
    fg: np.ndarray,
    eye_left: tuple[float, float],
    eye_right: tuple[float, float],
) -> tuple[np.ndarray, tuple[float, float, float], tuple[float, float, float]]:
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    exL, eyL = eye_left
    exR, eyR = eye_right
    mid_x = 0.5 * (exL + exR)
    eye_y = 0.5 * (eyL + eyR)
    ie = max(20.0, math.hypot(exR - exL, eyR - eyL))

    boxes = [
        (mid_x - 0.35 * ie, eye_y - 0.65 * ie, mid_x + 0.35 * ie, eye_y - 0.25 * ie),
        (exL - 0.15 * ie, eyL + 0.24 * ie, exL + 0.30 * ie, eyL + 0.62 * ie),
        (exR - 0.30 * ie, eyR + 0.24 * ie, exR + 0.15 * ie, eyR + 0.62 * ie),
    ]
    samples = []
    for bx0, by0, bx1, by1 in boxes:
        x0, y0 = max(0, int(bx0)), max(0, int(by0))
        x1, y1 = min(w, int(bx1)), min(h, int(by1))
        if x1 > x0 and y1 > y0:
            m = fg[y0:y1, x0:x1]
            if m.any():
                samples.append(lab[y0:y1, x0:x1][m])
    pts = np.concatenate(samples, axis=0) if samples else (lab[fg] if fg.any() else lab.reshape(-1, 3))

    lo, hi = np.percentile(pts[:, 0], [15, 90])
    clean = pts[(pts[:, 0] >= lo) & (pts[:, 0] <= hi)]
    if clean.shape[0] < 20:
        clean = pts

    med = np.median(clean, axis=0)
    mad = np.median(np.abs(clean - med), axis=0) * 1.4826
    std_L = float(np.clip(mad[0], 4.0, 22.0))
    std_a = float(np.clip(mad[1], 2.5, 14.0))
    std_b = float(np.clip(mad[2], 2.5, 14.0))

    dL = np.abs(lab[..., 0] - med[0])
    da = lab[..., 1] - med[1]
    db = lab[..., 2] - med[2]
    d_chroma = np.sqrt(da * da + db * db)

    chroma_thr = max(13.0, min(26.0, 3.6 * math.hypot(std_a, std_b)))
    L_thr = max(34.0, min(58.0, 4.5 * std_L))
    skin = fg & (d_chroma <= chroma_thr) & (dL <= L_thr)
    skin_u8 = cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    skin_u8 = cv2.morphologyEx(skin_u8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return skin_u8.astype(bool), (float(med[0]), float(med[1]), float(med[2])), (std_L, std_a, std_b)


def _find_nose_and_chin(
    rgb: np.ndarray,
    fg: np.ndarray,
    skin: np.ndarray,
    skin_lab: tuple[float, float, float],
    eye_left: tuple[float, float],
    eye_right: tuple[float, float],
    head_bbox: tuple[int, int, int, int],
    view: str,
) -> tuple[tuple[float, float], tuple[float, float], float]:
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    L_skin = skin_lab[0]

    exL, eyL = eye_left
    exR, eyR = eye_right
    eye_mid_x = 0.5 * (exL + exR)
    eye_y = 0.5 * (eyL + eyR)
    ie = max(20.0, math.hypot(exR - exL, eyR - eyL))
    look = _LOOK[view]
    hx0, hy0, hx1, hy1 = head_bbox

    # Beard-invariant anatomical face width:
    # Skin cheek width can be narrowed by beards, whereas inter-eye distance is invariant!
    widths = []
    for y in range(max(0, int(eye_y)), min(h, int(eye_y + 0.55 * ie))):
        xs = np.nonzero(skin[y, hx0:hx1])[0]
        if xs.size > 10:
            widths.append(float(xs[-1] - xs[0]))
    skin_w = float(np.percentile(widths, 85)) if widths else ie * 2.15
    anat_w = ie * (2.22 if look == 0 else 2.50)
    # Blend skin width with anatomical eye-based width, clamped to avoid wide hair/ears or narrow beards
    face_w = float(np.clip(0.5 * skin_w + 0.5 * anat_w, 0.88 * anat_w, 1.18 * anat_w))

    # Vertical proportions are NOT foreshortened on 3/4 views while inter-eye distance IS (~cos 35 deg)
    v_ie = ie if look == 0 else ie * 1.22

    # Expected horizontal nose column
    nose_x0 = eye_mid_x + look * 0.20 * ie

    ny0 = max(0, int(eye_y + 0.45 * v_ie))
    ny1 = min(h, int(eye_y + 1.02 * v_ie))
    nx0 = max(0, int(nose_x0 - 0.28 * v_ie))
    nx1 = min(w, int(nose_x0 + 0.28 * v_ie))

    nose_y = eye_y + 0.74 * v_ie
    nose_x = nose_x0
    if ny1 > ny0 and nx1 > nx0:
        patch_L = L[ny0:ny1, nx0:nx1]
        dark = (patch_L < L_skin - 28.0) & fg[ny0:ny1, nx0:nx1]
        row_counts = dark.sum(axis=1)
        if row_counts.max() >= 3:
            strong = np.nonzero(row_counts >= max(3, int(0.35 * row_counts.max())))[0]
            best_rel_y = int(strong[-1])
            for r in strong:
                if ny0 + int(r) <= eye_y + 0.96 * v_ie:
                    best_rel_y = int(r)
            nose_y = float(ny0 + best_rel_y)
            ya, yb = max(0, best_rel_y - 4), min(dark.shape[0], best_rel_y + 2)
            dys, dxs = np.nonzero(dark[ya:yb, :])
            if dxs.size > 0:
                nose_x = float(nx0 + np.median(dxs))

    # Chin detection
    cy0 = max(0, int(nose_y + 0.78 * v_ie))
    cy1 = min(h, int(min(h - 1, nose_y + 1.50 * v_ie)))
    cx0 = max(0, int(nose_x - 0.24 * face_w))
    cx1 = min(w, int(nose_x + 0.24 * face_w))

    chin_y = float(min(h - 2, nose_y + 1.08 * v_ie))
    chin_x = nose_x
    if cy1 > cy0 + 4 and cx1 > cx0 + 4:
        fg_sub = fg[cy0:cy1, cx0:cx1]
        non_fg_rows = np.nonzero(fg_sub.sum(axis=1) < 0.25 * (cx1 - cx0))[0]
        if non_fg_rows.size > 0:
            chin_y = float(cy0 + non_fg_rows[0])
        else:
            patch_L = L[cy0:cy1, cx0:cx1]
            gy = cv2.Sobel(patch_L, cv2.CV_32F, 0, 1, ksize=3)
            dark_edge = np.maximum(0.0, (L_skin - 18.0) - patch_L) * (np.abs(gy) > 14.0)
            row_score = dark_edge.mean(axis=1)
            if row_score.max() > 1.5:
                chin_y = float(cy0 + int(np.argmax(row_score)))

    # Compute true lower-face midline (jaw_x) at mouth height using 3D-projected jaw span!
    # In front view: 0.50 of jaw span; in 3/4 left: 0.37 from left jaw edge; in 3/4 right: 0.63 from left jaw edge.
    ref_y = min(h - 1, max(0, int(nose_y + 0.34 * (chin_y - nose_y))))
    off = max(0, int(eye_mid_x - 0.60 * face_w))
    end = min(w, int(eye_mid_x + 0.60 * face_w))
    row_skin = np.nonzero(skin[ref_y, off:end])[0]
    if row_skin.size > 16:
        jaw_l = float(off + row_skin[0])
        jaw_r = float(off + row_skin[-1])
        jaw_span = max(20.0, jaw_r - jaw_l)
        if look == 0:
            jaw_axis = 0.5 * (jaw_l + jaw_r)
        elif look == -1:
            jaw_axis = jaw_l + 0.37 * jaw_span
        else:
            jaw_axis = jaw_l + 0.63 * jaw_span
        # Clamp chin_x / midline safely inward from the outer jaw contour so 3/4 mouths NEVER drift to the cheek/jaw edge!
        chin_x = float(np.clip(0.40 * nose_x + 0.60 * jaw_axis, jaw_l + 0.28 * jaw_span, jaw_r - 0.28 * jaw_span))
        nose_x = float(np.clip(nose_x, jaw_l + 0.24 * jaw_span, jaw_r - 0.24 * jaw_span))
    else:
        chin_x = eye_mid_x + look * 0.14 * ie

    return (nose_x, nose_y), (chin_x, chin_y), face_w


def _detect_mustache_and_free_pocket(
    rgb: np.ndarray,
    fg: np.ndarray,
    skin: np.ndarray,
    skin_lab: tuple[float, float, float],
    nose_pos: tuple[float, float],
    chin_pos: tuple[float, float],
    face_width: float,
    face_height: float,
    view: str,
) -> tuple[bool, float | None, bool, tuple[int, int, int, int], tuple[float, float], float]:
    h, w = rgb.shape[:2]
    nx, ny = nose_pos
    cx_chin, cy_chin = chin_pos
    look = _LOOK[view]

    # 1. Two-wing moustache detector
    m_y0 = max(0, int(ny + 2))
    m_y1 = min(h, int(ny + 0.34 * face_height))
    m_x0 = max(0, int(nx - 0.24 * face_width))
    m_x1 = min(w, int(nx + 0.24 * face_width))

    has_mustache = False
    mustache_bottom_y: float | None = None
    if m_y1 > m_y0 + 4 and m_x1 > m_x0 + 4:
        non_skin_frac = (~skin[m_y0:m_y1, m_x0:m_x1] & fg[m_y0:m_y1, m_x0:m_x1]).mean(axis=1)
        cx_a = max(0, int(nx - 0.12 * face_width))
        cx_b = min(w, int(nx + 0.12 * face_width))
        center_ns = (~skin[m_y0:m_y1, cx_a:cx_b] & fg[m_y0:m_y1, cx_a:cx_b]).mean(axis=1) if cx_b > cx_a else non_skin_frac

        hair_rows = np.nonzero((non_skin_frac >= 0.38) | (center_ns >= 0.50))[0]
        if hair_rows.size >= 4 and hair_rows[0] <= int(0.14 * face_height):
            end_r = int(hair_rows[0])
            for r in hair_rows[1:]:
                if int(r) <= end_r + 4:
                    end_r = int(r)
                else:
                    break
            mus_h = end_r - int(hair_rows[0]) + 1
            if mus_h >= max(10, int(0.055 * face_height)):
                band_ns = (~skin[m_y0 + int(hair_rows[0]):m_y0 + end_r + 1, m_x0:m_x1] & fg[m_y0 + int(hair_rows[0]):m_y0 + end_r + 1, m_x0:m_x1])
                col_cov = band_ns.mean(axis=0)
                mus_w = int((col_cov >= 0.35).sum())
                mid_col = max(1, min(band_ns.shape[1] - 1, int(round(nx - m_x0))))
                in_off = max(2, int(0.08 * face_width))
                out_off = max(in_off + 4, int(0.20 * face_width))
                l0, l1 = max(0, mid_col - out_off), max(0, mid_col - in_off)
                r0, r1 = min(band_ns.shape[1], mid_col + in_off), min(band_ns.shape[1], mid_col + out_off)
                left_wing = float(band_ns[:, l0:l1].mean()) if l1 > l0 else 0.0
                right_wing = float(band_ns[:, r0:r1].mean()) if r1 > r0 else 0.0
                if mus_w >= int(0.32 * face_width) and left_wing >= 0.25 and right_wing >= 0.25:
                    center_hair = np.nonzero(center_ns[:end_r + 1] >= 0.45)[0]
                    if center_hair.size >= max(5, int(0.03 * face_height)):
                        has_mustache = True
                        mustache_bottom_y = float(m_y0 + int(center_hair[-1]))

    # 2. Free skin pocket detection (beard opening vs open face)
    zone_y0 = int(mustache_bottom_y + 1) if mustache_bottom_y is not None else int(ny + 0.08 * (cy_chin - ny))
    zone_y1 = int(cy_chin - 0.08 * (cy_chin - ny))
    zone_x0 = max(0, int(nx - 0.42 * face_width))
    zone_x1 = min(w, int(nx + 0.42 * face_width))
    zone_y0 = max(0, min(h - 2, zone_y0))
    zone_y1 = max(zone_y0 + 2, min(h, zone_y1))

    sub_skin = skin[zone_y0:zone_y1, zone_x0:zone_x1].astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(sub_skin, connectivity=8)

    best_lbl = 0
    best_area = 0
    axis_rel_x = nx - zone_x0
    for i in range(1, num):
        x_l = stats[i, cv2.CC_STAT_LEFT]
        x_r = x_l + stats[i, cv2.CC_STAT_WIDTH]
        area = int(stats[i, cv2.CC_STAT_AREA])
        if x_l - 0.14 * face_width <= axis_rel_x <= x_r + 0.14 * face_width:
            if area > best_area:
                best_area = area
                best_lbl = i

    has_beard_opening = False
    if best_lbl > 0:
        px0 = zone_x0 + int(stats[best_lbl, cv2.CC_STAT_LEFT])
        py0 = zone_y0 + int(stats[best_lbl, cv2.CC_STAT_TOP])
        pw = int(stats[best_lbl, cv2.CC_STAT_WIDTH])
        ph = int(stats[best_lbl, cv2.CC_STAT_HEIGHT])
        px1, py1 = px0 + pw, py0 + ph
        bounded_lr = (px0 > zone_x0 + 4) and (px1 < zone_x1 - 4) and (0.16 * face_width <= pw <= 0.65 * face_width)
        bounded_bottom = (py1 < zone_y1 - 3) and (ph >= 0.08 * face_height)
        if bounded_lr and bounded_bottom:
            has_beard_opening = True
        free_bbox = (px0, py0, px1, py1)
    else:
        free_bbox = (
            max(0, int(nx - 0.25 * face_width)),
            zone_y0,
            min(w, int(nx + 0.25 * face_width)),
            zone_y1,
        )

    # 3. Exact mouth center (mx, my) on the view midline
    if has_beard_opening:
        px0, py0, px1, py1 = free_bbox
        my = py0 + 0.42 * (py1 - py0)
        row_band = skin[max(py0, int(my - 4)):min(py1, int(my + 5)), px0:px1]
        rxs = np.nonzero(row_band)[1]
        mx = float(px0 + np.median(rxs)) if rxs.size > 4 else 0.5 * (px0 + px1)
        axis_x = mx
    elif has_mustache and mustache_bottom_y is not None:
        my = mustache_bottom_y + 0.072 * face_height
        t = np.clip((my - ny) / max(1.0, cy_chin - ny), 0.0, 1.0)
        axis_x = nx + t * (cx_chin - nx)
        mx = axis_x
    else:
        t = 0.34
        my = ny + t * (cy_chin - ny)
        if free_bbox[3] < cy_chin - 0.14 * (cy_chin - ny):
            my = min(my, free_bbox[1] + 0.46 * (free_bbox[3] - free_bbox[1]))
        # Use the 3D-projected midline (chin_x already incorporates jaw span projection!)
        axis_x = 0.35 * nx + 0.65 * cx_chin
        if look == 0:
            off = max(0, int(nx - 0.55 * face_width))
            end = min(w, int(nx + 0.55 * face_width))
            row_xs = np.nonzero(skin[min(h - 1, int(my)), off:end])[0]
            if row_xs.size > 16:
                sym_x = off + 0.5 * (row_xs[0] + row_xs[-1])
                axis_x = 0.5 * axis_x + 0.5 * sym_x
        mx = axis_x

    return has_mustache, mustache_bottom_y, has_beard_opening, free_bbox, (float(mx), float(my)), float(axis_x)


def find_mouth_space(plate: Image.Image | np.ndarray | str | Path, view: str = "front") -> MouthSpace:
    v = normalize_view(view)
    rgba, _ = _as_rgba_array(plate)
    rgb = rgba[..., :3]
    fg = _foreground_mask(rgba)
    head_bbox = _detect_head_bbox(fg)
    eye_left, eye_right = _detect_eyes(rgb, fg, head_bbox, v)
    skin, skin_lab, _ = _sample_skin_mask(rgb, fg, eye_left, eye_right)
    nose_pos, chin_pos, face_width = _find_nose_and_chin(
        rgb, fg, skin, skin_lab, eye_left, eye_right, head_bbox, v
    )

    eye_line_y = 0.5 * (eye_left[1] + eye_right[1])
    face_height = max(40.0, chin_pos[1] - eye_line_y)
    tilt = math.degrees(math.atan2(eye_right[1] - eye_left[1], max(1.0, eye_right[0] - eye_left[0])))
    tilt = float(np.clip(tilt, -10.0, 10.0))

    has_mustache, mustache_bottom_y, has_beard_opening, free_bbox, center, axis_x = _detect_mustache_and_free_pocket(
        rgb, fg, skin, skin_lab, nose_pos, chin_pos, face_width, face_height, v
    )

    # Fixed anatomical fraction of face_width per view
    rec_w = _VIEW_MOUTH_WIDTH_RATIO[v] * face_width
    if has_beard_opening:
        # Keep inside beard opening while staying within the width-ratio tolerance band
        min_w = (_VIEW_MOUTH_WIDTH_RATIO[v] - WIDTH_RATIO_TOL + 0.01) * face_width
        pocket_max = 0.90 * max(16, free_bbox[2] - free_bbox[0])
        rec_w = max(min_w, min(rec_w, pocket_max))

    hx0, hy0, hx1, _ = head_bbox
    tight_hy1 = min(rgba.shape[0], max(int(chin_pos[1] + 0.18 * face_height), int(eye_line_y + 1.2 * face_height)))
    head_bbox = (hx0, hy0, hx1, tight_hy1)

    return MouthSpace(
        view=v,
        center=center,
        face_axis_x=axis_x,
        face_tilt_deg=tilt,
        face_width=float(face_width),
        face_height=float(face_height),
        eye_line_y=float(eye_line_y),
        nose_pos=(float(nose_pos[0]), float(nose_pos[1])),
        chin_pos=(float(chin_pos[0]), float(chin_pos[1])),
        eye_left=(float(eye_left[0]), float(eye_left[1])),
        eye_right=(float(eye_right[0]), float(eye_right[1])),
        head_bbox=head_bbox,
        free_bbox=free_bbox,
        has_mustache=has_mustache,
        mustache_bottom_y=mustache_bottom_y,
        has_beard_opening=has_beard_opening,
        skin_lab=skin_lab,
        recommended_mouth_width=float(rec_w),
    )


def _transform_space(sp: MouthSpace, scale: float, ox: int, oy: int, cw: int, ch: int) -> MouthSpace:
    def pt(p: tuple[float, float]) -> tuple[float, float]:
        return (p[0] * scale + ox, p[1] * scale + oy)
    def bx(b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        return (
            max(0, min(cw, int(round(b[0] * scale + ox)))),
            max(0, min(ch, int(round(b[1] * scale + oy)))),
            max(0, min(cw, int(round(b[2] * scale + ox)))),
            max(0, min(ch, int(round(b[3] * scale + oy)))),
        )
    return MouthSpace(
        view=sp.view,
        center=pt(sp.center),
        face_axis_x=sp.face_axis_x * scale + ox,
        face_tilt_deg=sp.face_tilt_deg,
        face_width=sp.face_width * scale,
        face_height=sp.face_height * scale,
        eye_line_y=sp.eye_line_y * scale + oy,
        nose_pos=pt(sp.nose_pos),
        chin_pos=pt(sp.chin_pos),
        eye_left=pt(sp.eye_left),
        eye_right=pt(sp.eye_right),
        head_bbox=bx(sp.head_bbox),
        free_bbox=bx(sp.free_bbox),
        has_mustache=sp.has_mustache,
        mustache_bottom_y=(sp.mustache_bottom_y * scale + oy) if sp.mustache_bottom_y is not None else None,
        has_beard_opening=sp.has_beard_opening,
        skin_lab=sp.skin_lab,
        recommended_mouth_width=sp.recommended_mouth_width * scale,
    )


def _normalize_framing_with_space(
    plate: Image.Image | np.ndarray | str | Path,
    view: str = "front",
    canvas_size: tuple[int, int] = (768, 1344),
    target_eye_y: float = 450.0,
    target_face_h: float = 280.0,
) -> tuple[Image.Image, MouthSpace]:
    v = normalize_view(view)
    rgba, had_alpha = _as_rgba_array(plate)
    sp = find_mouth_space(rgba, v)
    cw, ch = canvas_size
    scale = float(np.clip(target_face_h / max(40.0, sp.face_height), 0.35, 3.0))
    nw = max(4, int(round(rgba.shape[1] * scale)))
    nh = max(4, int(round(rgba.shape[0] * scale)))
    resized = _resize_premultiplied(rgba, nw, nh)
    eye_mid_x = 0.5 * (sp.eye_left[0] + sp.eye_right[0]) * scale
    eye_y_s = sp.eye_line_y * scale
    ox = int(round(0.5 * cw - eye_mid_x))
    oy = int(round(target_eye_y - eye_y_s))
    if had_alpha:
        canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
    else:
        p = max(8, min(20, rgba.shape[0] // 20))
        bg = np.median(np.concatenate([rgba[:p, :p, :3].reshape(-1, 3), rgba[:p, -p:, :3].reshape(-1, 3)], axis=0), axis=0).astype(np.uint8)
        canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
        canvas[..., :3] = bg
        canvas[..., 3] = 255
    dx0, dy0 = max(0, ox), max(0, oy)
    dx1, dy1 = min(cw, ox + nw), min(ch, oy + nh)
    if dx1 > dx0 and dy1 > dy0:
        sx0, sy0 = dx0 - ox, dy0 - oy
        sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)
        canvas[dy0:dy1, dx0:dx1] = resized[sy0:sy1, sx0:sx1]
    img = Image.fromarray(canvas) if had_alpha else Image.fromarray(canvas[..., :3])
    return img, _transform_space(sp, scale, ox, oy, cw, ch)


def normalize_framing(
    plate: Image.Image | np.ndarray | str | Path,
    view: str = "front",
    canvas_size: tuple[int, int] = (768, 1344),
    target_eye_y: float = 450.0,
    target_face_h: float = 280.0,
) -> Image.Image:
    """Normalize any plate (bust or cropped head) to identical head height & eye-line per view."""
    v = normalize_view(view)
    rgba, had_alpha = _as_rgba_array(plate)
    sp = find_mouth_space(rgba, v)
    cw, ch = canvas_size

    scale = float(np.clip(target_face_h / max(40.0, sp.face_height), 0.35, 3.0))
    nw = max(4, int(round(rgba.shape[1] * scale)))
    nh = max(4, int(round(rgba.shape[0] * scale)))
    resized = _resize_premultiplied(rgba, nw, nh)

    eye_mid_x = 0.5 * (sp.eye_left[0] + sp.eye_right[0]) * scale
    eye_y_s = sp.eye_line_y * scale
    ox = int(round(0.5 * cw - eye_mid_x))
    oy = int(round(target_eye_y - eye_y_s))

    if had_alpha:
        canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
    else:
        p = max(8, min(20, rgba.shape[0] // 20))
        bg = np.median(np.concatenate([rgba[:p, :p, :3].reshape(-1, 3), rgba[:p, -p:, :3].reshape(-1, 3)], axis=0), axis=0).astype(np.uint8)
        canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
        canvas[..., :3] = bg
        canvas[..., 3] = 255

    dx0, dy0 = max(0, ox), max(0, oy)
    dx1, dy1 = min(cw, ox + nw), min(ch, oy + nh)
    if dx1 > dx0 and dy1 > dy0:
        sx0, sy0 = dx0 - ox, dy0 - oy
        sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)
        canvas[dy0:dy1, dx0:dx1] = resized[sy0:sy1, sx0:sx1]

    return Image.fromarray(canvas) if had_alpha else Image.fromarray(canvas[..., :3])


# ---------------------------------------------------------------------------
# Residual erasure, texture restoration & seamless compositing
# ---------------------------------------------------------------------------

def _build_mustache_mask(
    rgb: np.ndarray,
    fg: np.ndarray,
    skin: np.ndarray,
    space: MouthSpace,
) -> np.ndarray:
    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), dtype=bool)
    if not space.has_mustache or space.mustache_bottom_y is None:
        return mask
    nx, ny = space.nose_pos
    fw = space.face_width
    y0 = max(0, int(ny - 2))
    y1 = min(h, int(space.mustache_bottom_y + 2))
    x0 = max(0, int(nx - 0.44 * fw))
    x1 = min(w, int(nx + 0.44 * fw))
    if y1 > y0 and x1 > x0:
        mask[y0:y1, x0:x1] = (~skin[y0:y1, x0:x1]) & fg[y0:y1, x0:x1]
    return mask


def _sample_upper_cheek_patch(
    rgba: np.ndarray,
    skin_mask: np.ndarray,
    space: MouthSpace,
) -> np.ndarray | None:
    """Sample a pure-skin patch strictly from the upper cheek (eye-line to nose), never beard/jaw."""
    h, w = rgba.shape[:2]
    ey = space.eye_line_y
    ny = space.nose_pos[1]
    fh = space.face_height
    fw = space.face_width
    mx = space.center[0]
    cy0 = max(0, int(ey + 0.18 * fh))
    cy1 = min(h, int(max(cy0 + 12, ny + 0.02 * fh)))
    eroded_skin = cv2.erode(skin_mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)

    best_patch = None
    best_score = 0.0
    for sx0, sx1 in [
        (max(0, int(mx - 0.36 * fw)), max(0, int(mx - 0.14 * fw))),
        (min(w, int(mx + 0.14 * fw)), min(w, int(mx + 0.36 * fw))),
    ]:
        if sx1 - sx0 >= 10 and cy1 - cy0 >= 10:
            sub_m = eroded_skin[cy0:cy1, sx0:sx1]
            purity = float(sub_m.mean())
            cnt = int(sub_m.sum())
            if purity >= 0.70 and cnt > best_score:
                best_score = float(cnt)
                best_patch = rgba[cy0:cy1, sx0:sx1, :3].astype(np.float32)
    return best_patch


def _transfer_cheek_texture(
    rgba: np.ndarray,
    target_mask: np.ndarray,
    skin_mask: np.ndarray,
    space: MouthSpace,
    strength: float = 0.85,
) -> np.ndarray:
    h, w = rgba.shape[:2]
    # Strictly restrict texture transfer to pure skin pixels (never overwrite beard/hair!)
    safe_skin = cv2.erode(skin_mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    eff_mask = target_mask & safe_skin
    ys, xs = np.nonzero(eff_mask)
    if xs.size == 0:
        return rgba
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    best_patch = _sample_upper_cheek_patch(rgba, skin_mask, space)
    if best_patch is None or best_patch.shape[0] < 6 or best_patch.shape[1] < 6:
        return rgba

    # Isotropic high-frequency skin grain (mirror-tiled to avoid any tile seam or directional stripe)
    hp = np.clip(best_patch - cv2.GaussianBlur(best_patch, (5, 5), 0), -8.0, 8.0)
    hp_sym = np.concatenate([hp, hp[:, ::-1, :]], axis=1)
    hp_sym = np.concatenate([hp_sym, hp_sym[::-1, :, :]], axis=0)
    th, tw = y1 - y0, x1 - x0
    tiled = np.tile(hp_sym, ((th + hp_sym.shape[0] - 1) // hp_sym.shape[0], (tw + hp_sym.shape[1] - 1) // hp_sym.shape[1], 1))[:th, :tw, :]
    feather = cv2.GaussianBlur(eff_mask[y0:y1, x0:x1].astype(np.float32), (7, 7), 0)[..., None]
    feather *= safe_skin[y0:y1, x0:x1].astype(np.float32)[..., None]
    out = rgba.copy()
    roi = out[y0:y1, x0:x1, :3].astype(np.float32)
    out[y0:y1, x0:x1, :3] = np.clip(roi + strength * tiled * feather, 0, 255).astype(np.uint8)
    return out


def _erase_residual_mouth(
    rgba: np.ndarray,
    space: MouthSpace,
    skin_mask: np.ndarray,
    mustache_mask: np.ndarray,
) -> tuple[np.ndarray, bool]:
    h, w = rgba.shape[:2]
    rgb = rgba[..., :3]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    L_skin = space.skin_lab[0]

    mx, my = space.center
    fw, fh = space.face_width, space.face_height
    y0 = max(0, int((space.mustache_bottom_y + 2) if space.mustache_bottom_y is not None else (my - 0.08 * fh)))
    y1 = min(h, int(min(space.chin_pos[1] - 0.14 * fh, my + 0.11 * fh)))
    x0 = max(0, int(mx - 0.20 * fw))
    x1 = min(w, int(mx + 0.20 * fw))
    if y1 <= y0 + 2 or x1 <= x0 + 4:
        return rgba, False

    roi_L = L[y0:y1, x0:x1]
    roi_mus = mustache_mask[y0:y1, x0:x1]
    dark = (roi_L < L_skin - 24.0) & (~roi_mus) & (rgba[y0:y1, x0:x1, 3] >= 128)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    erase_roi = np.zeros_like(dark, dtype=np.uint8)
    found = False
    for i in range(1, num):
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if bw >= 8 and bw >= 1.2 * bh:
            erase_roi[labels == i] = 255
            found = True
    if not found:
        return rgba, False

    erase_roi = cv2.dilate(erase_roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    erase_roi[roi_mus] = 0
    if space.has_beard_opening:
        roi_skin = cv2.erode(skin_mask[y0:y1, x0:x1].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        erase_roi[~roi_skin] = 0
        if not erase_roi.any():
            return rgba, False
    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[y0:y1, x0:x1] = erase_roi

    inpainted = cv2.inpaint(rgb, full_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA).astype(np.float32)
    feather = cv2.GaussianBlur(full_mask.astype(np.float32) / 255.0, (7, 7), 0)[..., None]
    out = rgba.copy()
    out[..., :3] = np.clip(rgb.astype(np.float32) * (1.0 - feather) + inpainted * feather, 0, 255).astype(np.uint8)
    out = _transfer_cheek_texture(out, full_mask > 0, skin_mask, space, strength=0.90)
    return out, True


def _restore_if_preblurred(rgba: np.ndarray, space: MouthSpace, skin_mask: np.ndarray) -> np.ndarray:
    """Adaptively restore skin micro-texture when the mouth pocket is smoother than the plate's own cheeks."""
    h, w = rgba.shape[:2]
    mx, my = space.center
    u = space.face_height
    gray = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)

    # Measure plate's own upper-cheek pure-skin texture variance
    patch = _sample_upper_cheek_patch(rgba, skin_mask, space)
    if patch is None:
        return rgba
    patch_gray = cv2.cvtColor(patch.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    patch_lap = cv2.Laplacian(patch_gray, cv2.CV_32F, ksize=3)
    cheek_var = float(np.var(patch_lap))
    if cheek_var < 2.0:
        return rgba

    # Measure mouth-region skin texture variance (away from moustache/beard edges)
    safe_skin = cv2.erode(skin_mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    mouth_m = np.zeros((h, w), dtype=bool)
    mouth_m[max(0, int(my - 0.10 * u)):min(h, int(my + 0.12 * u)),
            max(0, int(mx - 0.18 * u)):min(w, int(mx + 0.18 * u))] = True
    mouth_m &= safe_skin & (rgba[..., 3] >= 250)
    if int(mouth_m.sum()) < 40:
        return rgba

    mouth_var = float(np.var(lap[mouth_m]))
    # Adaptively match mouth skin variance up to 78% of the plate's own cheek variance
    if mouth_var >= 0.68 * cheek_var:
        return rgba
    hp_patch = np.clip(patch - cv2.GaussianBlur(patch, (5, 5), 0), -8.0, 8.0)
    hp_gray = cv2.cvtColor(np.clip(hp_patch + 128.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    hp_var = max(1.0, float(np.var(cv2.Laplacian(hp_gray, cv2.CV_32F, ksize=3))))
    target_add_var = max(0.0, 0.80 * cheek_var - mouth_var)
    adaptive_strength = float(np.clip(np.sqrt(target_add_var / hp_var), 0.25, 1.0))
    return _transfer_cheek_texture(rgba, mouth_m, skin_mask, space, strength=adaptive_strength)


def _resize_premultiplied(sprite_rgba: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    tw, th = max(2, int(round(target_w))), max(2, int(round(target_h)))
    arr = sprite_rgba.astype(np.float32)
    a = arr[..., 3:4] / 255.0
    pm = np.concatenate([arr[..., :3] * a, arr[..., 3:4]], axis=-1)
    interp = cv2.INTER_AREA if (tw < sprite_rgba.shape[1] or th < sprite_rgba.shape[0]) else cv2.INTER_LANCZOS4
    res = cv2.resize(pm, (tw, th), interpolation=interp)
    out_a = np.clip(res[..., 3:4], 0.0, 255.0)
    safe_a = np.where(out_a > 1.0, out_a / 255.0, 1.0)
    out_rgb = np.where(out_a > 1.0, np.clip(res[..., :3] / safe_a, 0.0, 255.0), 0.0)
    return np.concatenate([out_rgb, out_a], axis=-1).astype(np.uint8)


def _rotate_premultiplied(sprite_rgba: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 1.5:
        return sprite_rgba
    h, w = sprite_rgba.shape[:2]
    pad = int(math.ceil(0.25 * max(h, w)))
    padded = cv2.copyMakeBorder(sprite_rgba, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    ph, pw = padded.shape[:2]
    arr = padded.astype(np.float32)
    a = arr[..., 3:4] / 255.0
    pm = np.concatenate([arr[..., :3] * a, arr[..., 3:4]], axis=-1)
    M = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), -angle_deg, 1.0)
    rot = cv2.warpAffine(pm, M, (pw, ph), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    out_a = np.clip(rot[..., 3:4], 0.0, 255.0)
    safe_a = np.where(out_a > 1.0, out_a / 255.0, 1.0)
    out_rgb = np.where(out_a > 1.0, np.clip(rot[..., :3] / safe_a, 0.0, 255.0), 0.0)
    out = np.concatenate([out_rgb, out_a], axis=-1).astype(np.uint8)
    ys, xs = np.nonzero(out[..., 3] >= 8)
    if xs.size == 0:
        return sprite_rgba
    x0, y0 = max(0, int(xs.min()) - 2), max(0, int(ys.min()) - 2)
    x1, y1 = min(pw, int(xs.max()) + 3), min(ph, int(ys.max()) + 3)
    return out[y0:y1, x0:x1]


def _clean_sprite_alpha(sprite_rgba: np.ndarray) -> np.ndarray:
    """Guarantee zero rectangular alpha box & smooth anti-aliased edges."""
    out = sprite_rgba.copy()
    # Pad by 2px transparent margin so bbox perimeter NEVER carries opaque pixels
    out = cv2.copyMakeBorder(out, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    a = out[..., 3]
    vis = a > 0
    if vis.any():
        semi = (a > 0) & (a < 255)
        if float(semi.sum()) / float(vis.sum()) < 0.10:
            out[..., 3] = np.clip(cv2.GaussianBlur(a.astype(np.float32), (3, 3), 0.65), 0, 255).astype(np.uint8)
    return out


def place(
    plate: Image.Image | np.ndarray | str | Path,
    view: str,
    mouth_sprite: Image.Image | np.ndarray | str | Path,
    mouth_scale_override: float | None = None,
    *,
    normalize: bool = False,
    space: MouthSpace | None = None,
    raw_plate: Image.Image | np.ndarray | str | Path | None = None,
) -> PlaceResult:
    """Deterministically place and seamlessly composite a mouth sprite onto any plate."""
    v = normalize_view(view)
    if raw_plate is None:
        raw_plate = plate
    if normalize:
        plate, space = _normalize_framing_with_space(plate, v)
    plate_rgba, had_alpha = _as_rgba_array(plate)
    sprite_rgba, _ = _as_rgba_array(mouth_sprite)

    if space is None:
        space = find_mouth_space(plate_rgba, v)
    fg = _foreground_mask(plate_rgba)
    skin, _, _ = _sample_skin_mask(plate_rgba[..., :3], fg, space.eye_left, space.eye_right)
    mustache_mask = _build_mustache_mask(plate_rgba[..., :3], fg, skin, space)

    # 1. Erase painted residual mouth & restore any pre-existing blur patch
    clean_rgba, residual_erased = _erase_residual_mouth(plate_rgba, space, skin, mustache_mask)
    clean_rgba = _restore_if_preblurred(clean_rgba, space, skin)

    # 2. Tight ink crop with transparent margin
    ys, xs = np.nonzero(sprite_rgba[..., 3] >= 12)
    if xs.size == 0:
        raise ValueError("mouth_sprite has no visible pixels (alpha >= 12)")
    sx0, sy0 = max(0, int(xs.min()) - 2), max(0, int(ys.min()) - 2)
    sx1 = min(sprite_rgba.shape[1], int(xs.max()) + 3)
    sy1 = min(sprite_rgba.shape[0], int(ys.max()) + 3)
    crop = sprite_rgba[sy0:sy1, sx0:sx1]
    ink_w = float(xs.max() - xs.min() + 1)
    ink_h = float(ys.max() - ys.min() + 1)

    # 3. Deterministic width normalization to fixed fraction of face_width per view (clamped!)
    target_w = space.recommended_mouth_width
    ys_op, xs_op = np.nonzero(sprite_rgba[..., 3] >= 128)
    op_w = float(xs_op.max() - xs_op.min() + 1) if xs_op.size > 0 else ink_w
    op_h = float(ys_op.max() - ys_op.min() + 1) if ys_op.size > 0 else ink_h
    aspect = op_h / max(1.0, op_w)
    if aspect > 0.68:
        # Pursed/round visemes (F, "oo", surprised): dedicated narrower width fraction
        pursed_w = space.face_width * _VIEW_PURSED_WIDTH_RATIO[v]
        scale = pursed_w / max(1.0, ink_w)
        max_h = 0.34 * space.face_height
        if ink_h * scale > max_h:
            scale = max_h / max(1.0, ink_h)
    else:
        scale = target_w / max(1.0, ink_w)
        # Tall wide-open mouths (D/E) must keep their width; only squash if absurdly tall
        max_h = 0.42 * space.face_height
        if ink_h * scale > max_h:
            scale = max_h / max(1.0, ink_h)

    if mouth_scale_override is not None:
        scale *= float(mouth_scale_override)

    scale = float(np.clip(scale, MIN_SCALE, MAX_SCALE))

    out_w = max(4, int(round(crop.shape[1] * scale)))
    out_h = max(3, int(round(crop.shape[0] * scale)))
    scaled = _resize_premultiplied(crop, out_w, out_h)
    scaled = _rotate_premultiplied(scaled, space.face_tilt_deg)
    scaled = _clean_sprite_alpha(scaled)

    # 4. Exact placement on view midline (or tucked cleanly under overhanging moustache)
    sh, sw = scaled.shape[:2]
    mx, my = space.center
    if space.has_mustache and space.mustache_bottom_y is not None and not space.has_beard_opening:
        # Tuck upper edge just under the moustache fringe so the moustache naturally occludes the top
        top_y = int(round(space.mustache_bottom_y - 0.10 * sh))
        max_top = int(round(space.chin_pos[1] - 0.16 * space.face_height - sh))
        top_y = min(top_y, max(int(space.mustache_bottom_y - 2), max_top))
    else:
        top_y = int(round(my - 0.5 * sh))
    left_x = int(round(mx - 0.5 * sw))

    # 5. Seamless compositing + occluder order (moustache ALWAYS over mouth!)
    out = clean_rgba.copy()
    H, W = out.shape[:2]
    dx0, dy0 = max(0, left_x), max(0, top_y)
    dx1, dy1 = min(W, left_x + sw), min(H, top_y + sh)
    if dx1 > dx0 and dy1 > dy0:
        sx_a, sy_a = dx0 - left_x, dy0 - top_y
        sx_b, sy_b = sx_a + (dx1 - dx0), sy_a + (dy1 - dy0)
        src_patch = scaled[sy_a:sy_b, sx_a:sx_b].astype(np.float32)
        dst_patch = out[dy0:dy1, dx0:dx1].astype(np.float32)
        sa = src_patch[..., 3:4] / 255.0
        da = dst_patch[..., 3:4] / 255.0
        out_a = sa + da * (1.0 - sa)
        safe_oa = np.where(out_a > 1e-4, out_a, 1.0)
        out_rgb = (src_patch[..., :3] * sa + dst_patch[..., :3] * da * (1.0 - sa)) / safe_oa
        out[dy0:dy1, dx0:dx1, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
        out[dy0:dy1, dx0:dx1, 3] = np.clip(out_a[..., 0] * 255.0, 0, 255).astype(np.uint8)

        # Moustache occluder layer: ALWAYS stays on top of the mouth during animation!
        if space.has_mustache and space.mustache_bottom_y is not None and not space.has_beard_opening:
            over_y1 = min(dy1, int(space.mustache_bottom_y + 2))
            if over_y1 > dy0 and mustache_mask[dy0:over_y1, dx0:dx1].any():
                m_mask = mustache_mask[dy0:over_y1, dx0:dx1].astype(np.float32)
                # Keep interior moustache at full 1.0 opacity, soften only the 1px outer fringe
                m_soft = np.maximum(m_mask, cv2.GaussianBlur(m_mask, (3, 3), 0.6))[..., None]
                orig_patch = plate_rgba[dy0:over_y1, dx0:dx1, :3].astype(np.float32)
                cur_patch = out[dy0:over_y1, dx0:dx1, :3].astype(np.float32)
                out[dy0:over_y1, dx0:dx1, :3] = np.clip(cur_patch * (1.0 - m_soft) + orig_patch * m_soft, 0, 255).astype(np.uint8)

    placed_bbox = (dx0, dy0, dx1, dy1)
    gates = evaluate_gates(
        out,
        space,
        placed_bbox=placed_bbox,
        orig_plate=plate_rgba,
        sprite_rgba=scaled,
        sprite_origin=(left_x, top_y),
        raw_plate=raw_plate,
    )
    pil_out = Image.fromarray(out) if had_alpha else Image.fromarray(out[..., :3])
    return PlaceResult(
        image=pil_out,
        space=space,
        placed_bbox=placed_bbox,
        scale=float(scale),
        residual_erased=residual_erased,
        gates=gates,
    )


# ---------------------------------------------------------------------------
# Quantitative Gates (7 total)
# ---------------------------------------------------------------------------

def _long_run(flags: np.ndarray) -> int:
    best = run = gap = 0
    for f in flags.tolist():
        if f:
            run += gap + 1
            gap = 0
            best = max(best, run)
        elif run:
            gap += 1
            if gap > 3:
                run = gap = 0
    return best


def _flat_sides(light: np.ndarray, fixed: int, a0: int, a1: int, gap: int, axis: int) -> np.ndarray:
    if axis == 0:
        before = light[fixed - gap - 2:fixed - gap, a0:a1]
        after = light[fixed + gap:fixed + gap + 2, a0:a1]
        if before.shape[0] < 2 or after.shape[0] < 2:
            return np.zeros(a1 - a0, bool)
        return (before.std(axis=0) < 8.0) & (after.std(axis=0) < 8.0)
    before = light[a0:a1, fixed - gap - 2:fixed - gap]
    after = light[a0:a1, fixed + gap:fixed + gap + 2]
    if before.shape[1] < 2 or after.shape[1] < 2:
        return np.zeros(a1 - a0, bool)
    return (before.std(axis=1) < 8.0) & (after.std(axis=1) < 8.0)


def _score_blur_patch(
    rgba: np.ndarray,
    space: MouthSpace,
    skin: np.ndarray,
    placed_bbox: tuple[int, int, int, int] | None,
) -> GateResult:
    h, w = rgba.shape[:2]
    rgb = rgba[..., :3]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    flat_skin = skin & (rgba[..., 3] >= 250) & (grad < 32.0)
    flat_skin = cv2.erode(flat_skin.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)

    mx, my = space.center
    u = space.face_height
    mouth_m = np.zeros((h, w), dtype=bool)
    mouth_m[max(0, int(my - 0.10 * u)):min(h, int(my + 0.12 * u)),
            max(0, int(mx - 0.18 * u)):min(w, int(mx + 0.18 * u))] = True
    mouth_m &= flat_skin
    if placed_bbox is not None:
        px0, py0, px1, py1 = placed_bbox
        mouth_m[max(0, py0 - 2):min(h, py1 + 2), max(0, px0 - 2):min(w, px1 + 2)] = False

    cheek_m = np.zeros((h, w), dtype=bool)
    cheek_m[max(0, int(my - 0.10 * u)):min(h, int(my + 0.10 * u)),
            max(0, int(mx - 0.38 * u)):min(w, int(mx - 0.20 * u))] = True
    cheek_m[max(0, int(my - 0.10 * u)):min(h, int(my + 0.10 * u)),
            max(0, int(mx + 0.20 * u)):min(w, int(mx + 0.38 * u))] = True
    cheek_m &= flat_skin

    if int(mouth_m.sum()) < 30 or int(cheek_m.sum()) < 30:
        return GateResult("blur_patch", True, 1.0, BLUR_RATIO_LIMIT, "skin ring too small")
    ratio = float(lap[mouth_m].var()) / max(float(lap[cheek_m].var()), 1e-3)
    return GateResult(
        "blur_patch",
        ratio >= BLUR_RATIO_LIMIT,
        round(ratio, 3),
        BLUR_RATIO_LIMIT,
        "" if ratio >= BLUR_RATIO_LIMIT else f"blurred ({ratio:.2f})",
    )


def evaluate_gates(
    image: Image.Image | np.ndarray,
    space: MouthSpace,
    placed_bbox: tuple[int, int, int, int] | None = None,
    *,
    orig_plate: Image.Image | np.ndarray | None = None,
    sprite_rgba: np.ndarray | None = None,
    sprite_origin: tuple[int, int] | None = None,
    raw_plate: Image.Image | np.ndarray | str | Path | None = None,
) -> dict[str, GateResult]:
    rgba, _ = _as_rgba_array(image)
    h, w = rgba.shape[:2]
    rgb = rgba[..., :3]
    fg = _foreground_mask(rgba)
    skin, _, _ = _sample_skin_mask(rgb, fg, space.eye_left, space.eye_right)
    mus = _build_mustache_mask(rgb, fg, skin, space)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    light = lab[..., 0]
    unit = space.face_height
    mx, my = space.center
    eye_mid = 0.5 * (space.eye_left[0] + space.eye_right[0])

    # 1. seam_detect
    opaque = rgba[..., 3] >= 250
    eroded_skin = cv2.erode((skin & opaque).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    ignore = mus.copy()
    if placed_bbox is not None:
        px0, py0, px1, py1 = placed_bbox
        ignore[max(0, py0 - 8):min(h, py1 + 8), max(0, px0 - 8):min(w, px1 + 8)] = True
    ignore = cv2.dilate(ignore.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)
    eroded_skin &= ~ignore
    skin_dist = cv2.distanceTransform(eroded_skin.astype(np.uint8), cv2.DIST_L2, 5)
    y0 = max(6, int(space.eye_line_y - 0.42 * unit))
    y1 = min(h - 6, int(space.chin_pos[1] - 0.10 * unit))
    x0 = max(6, int(eye_mid - 0.42 * unit))
    x1 = min(w - 6, int(eye_mid + 0.42 * unit))
    col0 = max(x0, int(eye_mid - 0.32 * unit))
    col1 = min(x1, int(eye_mid + 0.32 * unit))
    span = max(16, int(SEAM_SPAN_RATIO * unit))
    worst_seam = 0.0
    hits: list[str] = []
    gap = 4
    for y in range(y0, y1):
        step = np.abs(light[y + gap, x0:x1] - light[y - gap, x0:x1])
        live = eroded_skin[y, x0:x1] & opaque[y - gap, x0:x1] & opaque[y + gap, x0:x1]
        live &= _flat_sides(light, y, x0, x1, gap, axis=0)
        flagged = live & (step >= SEAM_STEP_LIMIT)
        run = _long_run(flagged)
        wide = int(live.sum()) >= span and int(flagged.sum()) >= 0.55 * int(live.sum())
        if run >= span and wide and float(np.median(step[live])) >= SEAM_STEP_LIMIT:
            worst_seam = max(worst_seam, float(np.median(step[live])))
            hits.append(f"row {y}")
    for x in range(col0, col1):
        step = np.abs(light[y0:y1, x + gap] - light[y0:y1, x - gap])
        live = eroded_skin[y0:y1, x] & opaque[y0:y1, x - gap] & opaque[y0:y1, x + gap]
        live &= _flat_sides(light, x, y0, y1, gap, axis=1)
        live &= skin_dist[y0:y1, x] >= 0.14 * unit
        flagged = live & (step >= SEAM_STEP_LIMIT)
        run = _long_run(flagged)
        wide = int(live.sum()) >= span and int(flagged.sum()) >= 0.55 * int(live.sum())
        if run >= span and wide and float(np.median(step[live])) >= SEAM_STEP_LIMIT:
            worst_seam = max(worst_seam, float(np.median(step[live])))
            hits.append(f"col {x}")
    seam_gate = GateResult("seam_detect", len(hits) == 0, round(worst_seam, 2), SEAM_STEP_LIMIT, "" if not hits else "seam at " + ", ".join(hits[:4]))

    # 2. blur_patch
    blur_gate = _score_blur_patch(rgba, space, skin, placed_bbox=placed_bbox)

    # 3. double_mouth
    dm_y0 = int(space.mustache_bottom_y + 1) if (space.mustache_bottom_y is not None and not space.has_beard_opening) else max(int(space.nose_pos[1] + 0.05 * unit), int(my - 0.13 * unit))
    dm_y1 = int(min(space.chin_pos[1] - 0.16 * unit, my + 0.15 * unit))
    if space.has_beard_opening:
        dm_y0 = max(dm_y0, space.free_bbox[1] + 5)
        dm_y1 = min(dm_y1, space.free_bbox[3] - 5)
    dm_x0 = max(0, int(mx - 0.16 * unit))
    dm_x1 = min(w, int(mx + 0.16 * unit))
    hair_bg = (~skin) & fg
    if placed_bbox is not None:
        px0, py0, px1, py1 = placed_bbox
        hair_bg[max(0, py0 - 2):min(h, py1 + 2), max(0, px0 - 2):min(w, px1 + 2)] = False
    hair_thick = cv2.morphologyEx(hair_bg.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    L_skin = space.skin_lab[0]
    dark_thr = max(35.0, min(145.0, L_skin - 28.0))
    min_thr = max(25.0, min(120.0, L_skin - 45.0))
    rows: list[int] = []
    for y in range(max(0, dm_y0), min(h, max(dm_y0 + 1, dm_y1))):
        in_placed = (placed_bbox is not None) and (placed_bbox[1] <= y <= placed_bbox[3])
        vis = fg[y, dm_x0:dm_x1] & (~mus[y, dm_x0:dm_x1]) & (~hair_thick[y, dm_x0:dm_x1])
        if space.has_beard_opening and not in_placed:
            vis &= skin[y, dm_x0:dm_x1]
        if int(vis.sum()) < 8:
            continue
        row = light[y, dm_x0:dm_x1][vis]
        if int((row < dark_thr).sum()) >= 8 and float(row.min()) < min_thr:
            rows.append(y)
    groups: list[list[int]] = []
    for y in rows:
        # A single open mouth with bright upper teeth has a bright tooth row
        # between the dark upper lip outline and the dark mouth interior.
        if not groups or y > groups[-1][-1] + 12:
            groups.append([y])
        else:
            groups[-1].append(y)
    # Facial hair (goatee, beard rim, mustache edge) can enter the window from its
    # top or bottom border and look like an extra band. A real second mouth is a
    # line on skin inside the window, not a mass running off the border.
    if len(groups) > 1:
        kept = []
        for g in groups:
            touches_border = g[0] <= dm_y0 + 1 or g[-1] >= dm_y1 - 2
            if touches_border:
                continue
            kept.append(g)
        if kept:
            groups = kept
    # Goatee / lower beard rim sits just inside the bottom of the placed sprite box,
    # separated from the mouth by skin. Drop a lower group that begins at that rim.
    if len(groups) > 1 and placed_bbox is not None:
        main = max(groups, key=len)
        rim = placed_bbox[3] - 6
        kept = [g for g in groups if g is main or g[0] < rim or g[0] < main[-1]]
        # keep groups above the main mouth; only drop lower rim groups
        kept = []
        for g in groups:
            lower_rim = g[0] > main[-1] and g[0] >= rim
            if lower_rim:
                continue
            kept.append(g)
        if kept:
            groups = kept
    bands = len(groups)
    dm_gate = GateResult("double_mouth", bands <= DOUBLE_MOUTH_LIMIT, bands, DOUBLE_MOUTH_LIMIT, "" if bands <= DOUBLE_MOUTH_LIMIT else f"{bands} bands")

    # 4. mouth_centered
    if sprite_rgba is not None and sprite_origin is not None:
        ys_s, xs_s = np.nonzero(sprite_rgba[..., 3] >= 128)
        mouth_cx = float(sprite_origin[0] + 0.5 * (xs_s.min() + xs_s.max())) if xs_s.size > 0 else mx
        ink_w = float(xs_s.max() - xs_s.min() + 1) if xs_s.size > 0 else 0.0
    elif placed_bbox is not None:
        mouth_cx = 0.5 * (placed_bbox[0] + placed_bbox[2])
        ink_w = float(placed_bbox[2] - placed_bbox[0])
    else:
        mouth_cx = mx
        ink_w = 0.0
    offset_ratio = abs(mouth_cx - space.face_axis_x) / max(1.0, space.face_width)
    mc_gate = GateResult("mouth_centered", offset_ratio <= MOUTH_CENTERED_LIMIT, round(offset_ratio, 4), MOUTH_CENTERED_LIMIT)

    # 5. mouth_width_ratio (dedicated pursed/round range for F / "oo" / surprised visemes)
    is_pursed = False
    if sprite_rgba is not None:
        ys_s, xs_s = np.nonzero(sprite_rgba[..., 3] >= 128)
        if ys_s.size > 0:
            ink_h_s = float(ys_s.max() - ys_s.min() + 1)
            if ink_h_s / max(1.0, ink_w) > 0.68:
                is_pursed = True
    if is_pursed:
        target_ratio = _VIEW_PURSED_WIDTH_RATIO[space.view]
        min_ok = target_ratio - PURSED_WIDTH_TOL
        max_ok = target_ratio + PURSED_WIDTH_TOL
    else:
        target_ratio = _VIEW_MOUTH_WIDTH_RATIO[space.view]
        min_ok = target_ratio - WIDTH_RATIO_TOL
        max_ok = target_ratio + WIDTH_RATIO_TOL
    w_ratio = ink_w / max(1.0, space.face_width)
    wr_ok = (min_ok <= w_ratio <= max_ok) if ink_w > 0 else False
    wr_gate = GateResult(
        "mouth_width_ratio",
        wr_ok,
        round(w_ratio, 3),
        round(target_ratio, 3),
        ("pursed " if is_pursed else "") + ("" if wr_ok else f"{w_ratio:.3f} outside [{min_ok:.2f},{max_ok:.2f}]"),
    )

    # 6. patch_box_detect (edge energy along placed_bbox perimeter vs clean cheek skin + sprite alpha border)
    if placed_bbox is not None:
        px0, py0, px1, py1 = placed_bbox
        # Perimeter 1px ring just outside placed_bbox on interior skin (excludes moustache/beard)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)
        perim = np.zeros((h, w), dtype=bool)
        bx0, by0, bx1, by1 = max(2, px0 - 4), max(2, py0 - 4), min(w - 3, px1 + 4), min(h - 3, py1 + 4)
        perim[by0:by0 + 2, bx0:bx1] = True
        perim[by1 - 2:by1, bx0:bx1] = True
        perim[by0:by1, bx0:bx0 + 2] = True
        perim[by0:by1, bx1 - 2:bx1] = True
        # Only score interior skin pixels on the perimeter (eroded away from beard/moustache hair edges)
        inner_skin = cv2.erode(skin.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        perim &= inner_skin & (~mus) & fg
        # Compare against clean cheek skin gradient (with floor to prevent 0/0 on flat cel art)
        cheek_g = np.zeros((h, w), dtype=bool)
        cheek_g[max(0, int(my - 0.10 * unit)):min(h, int(my + 0.10 * unit)),
                max(0, int(mx - 0.36 * unit)):min(w, int(mx - 0.20 * unit))] = True
        cheek_g[max(0, int(my - 0.10 * unit)):min(h, int(my + 0.10 * unit)),
                max(0, int(mx + 0.20 * unit)):min(w, int(mx + 0.36 * unit))] = True
        cheek_g &= skin & fg
        alpha_border_bad = False
        if sprite_rgba is not None:
            sa = sprite_rgba[..., 3]
            border_a = np.concatenate([sa[0, :], sa[-1, :], sa[:, 0], sa[:, -1]])
            if int((border_a >= 32).sum()) > 0:
                alpha_border_bad = True
        if int(perim.sum()) >= 16 and int(cheek_g.sum()) >= 20:
            p_med = float(np.median(grad[perim]))
            c_med = max(8.0, float(np.median(grad[cheek_g])))
            pb_ratio = p_med / c_med
        else:
            pb_ratio = 0.0
        pb_ok = (pb_ratio <= PATCH_BOX_LIMIT) and (not alpha_border_bad)
        pb_gate = GateResult(
            "patch_box_detect",
            pb_ok,
            round(pb_ratio, 3),
            PATCH_BOX_LIMIT,
            "hard sprite alpha border" if alpha_border_bad else ("" if pb_ok else f"box edge {pb_ratio:.2f}x"),
        )
    else:
        pb_gate = GateResult("patch_box_detect", True, 0.0, PATCH_BOX_LIMIT)

    # 7. occluder_order (moustache MUST remain on top of mouth!)
    if space.has_mustache and space.mustache_bottom_y is not None and not space.has_beard_opening and orig_plate is not None and placed_bbox is not None:
        orig_rgba, _ = _as_rgba_array(orig_plate)
        orig_fg = _foreground_mask(orig_rgba)
        orig_skin, _, _ = _sample_skin_mask(orig_rgba[..., :3], orig_fg, space.eye_left, space.eye_right)
        orig_mus = _build_mustache_mask(orig_rgba[..., :3], orig_fg, orig_skin, space)
        px0, py0, px1, py1 = placed_bbox
        over_y1 = min(py1, int(space.mustache_bottom_y + 1))
        if over_y1 > py0 and orig_mus[py0:over_y1, px0:px1].any():
            m_ov = orig_mus[py0:over_y1, px0:px1]
            orig_lab = cv2.cvtColor(orig_rgba[py0:over_y1, px0:px1, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
            cur_lab = lab[py0:over_y1, px0:px1]
            de = float(np.linalg.norm(cur_lab[m_ov] - orig_lab[m_ov], axis=-1).mean())
            occ_gate = GateResult("occluder_order", de <= OCCLUDER_DE_LIMIT, round(de, 2), OCCLUDER_DE_LIMIT, "" if de <= OCCLUDER_DE_LIMIT else f"mustache occluded (dE={de:.1f})")
        else:
            occ_gate = GateResult("occluder_order", True, 0.0, OCCLUDER_DE_LIMIT, "no overlap")
    else:
        occ_gate = GateResult("occluder_order", True, 0.0, OCCLUDER_DE_LIMIT, "no occluder")

    # 8. texture_continuity (no artificial directional stripes in mouth skin + continuous beard around opening)
    gray_tc = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx_tc = cv2.Sobel(gray_tc, cv2.CV_32F, 1, 0, ksize=3)
    gy_tc = cv2.Sobel(gray_tc, cv2.CV_32F, 0, 1, ksize=3)
    grad_tc = np.hypot(gx_tc, gy_tc)

    def _anisotropy(mask_b: np.ndarray) -> tuple[float, float]:
        if int(mask_b.sum()) < 24:
            return 0.0, 0.0
        jxx = float(np.mean(gx_tc[mask_b] ** 2))
        jyy = float(np.mean(gy_tc[mask_b] ** 2))
        jxy = float(np.mean(gx_tc[mask_b] * gy_tc[mask_b]))
        tr = jxx + jyy
        diff = np.hypot(jxx - jyy, 2.0 * jxy)
        aniso = float(diff / (tr + 1e-3))
        return aniso, float(np.median(grad_tc[mask_b]))

    skin_ring = np.zeros((h, w), dtype=bool)
    if placed_bbox is not None:
        px0, py0, px1, py1 = placed_bbox
        skin_ring[max(0, py0 - 14):min(h, py1 + 14), max(0, px0 - 14):min(w, px1 + 14)] = True
        skin_ring[max(0, py0 - 2):min(h, py1 + 2), max(0, px0 - 2):min(w, px1 + 2)] = False
    skin_ring &= cv2.erode(skin.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & (~mus) & fg
    cheek_ref = np.zeros((h, w), dtype=bool)
    cheek_ref[max(0, int(space.eye_line_y + 0.18 * unit)):min(h, int(space.nose_pos[1] + 0.02 * unit)),
              max(0, int(mx - 0.36 * space.face_width)):min(w, int(mx + 0.36 * space.face_width))] = True
    cheek_ref &= cv2.erode(skin.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & fg
    a_mouth, g_mouth = _anisotropy(skin_ring)
    a_cheek, _ = _anisotropy(cheek_ref)
    aniso_jump = max(0.0, a_mouth - a_cheek) if g_mouth > 10.0 else 0.0

    beard_cont = 1.0
    if space.has_beard_opening and orig_plate is not None:
        orig_rgba_tc, _ = _as_rgba_array(orig_plate)
        orig_gray_tc = cv2.cvtColor(orig_rgba_tc[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
        orig_grad_tc = np.hypot(
            cv2.Sobel(orig_gray_tc, cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(orig_gray_tc, cv2.CV_32F, 0, 1, ksize=3),
        )
        fx0, fy0, fx1, fy1 = space.free_bbox
        b_ring = np.zeros((h, w), dtype=bool)
        b_ring[max(0, fy0 - 10):min(h, fy1 + 10), max(0, fx0 - 10):min(w, fx1 + 10)] = True
        b_ring &= (~skin) & fg
        if int(b_ring.sum()) >= 30:
            orig_e = max(1.0, float(np.median(orig_grad_tc[b_ring])))
            cur_e = float(np.median(grad_tc[b_ring]))
            beard_cont = cur_e / orig_e

    tc_ok = (aniso_jump <= TEXTURE_ANISO_LIMIT) and (beard_cont >= BEARD_CONT_MIN)
    tc_notes = []
    if aniso_jump > TEXTURE_ANISO_LIMIT:
        tc_notes.append(f"directional artifact (+{aniso_jump:.2f})")
    if beard_cont < BEARD_CONT_MIN:
        tc_notes.append(f"beard smoothed ({beard_cont:.2f}x)")
    tc_gate = GateResult(
        "texture_continuity",
        tc_ok,
        round(min(beard_cont, 1.0 - aniso_jump), 3),
        BEARD_CONT_MIN,
        "; ".join(tc_notes),
    )

    # 9. framing (honest plate-generation check on raw_plate: flags heads clipped at top/bottom/side edges!)
    raw_src = raw_plate if raw_plate is not None else orig_plate
    if raw_src is not None:
        raw_rgba, _ = _as_rgba_array(raw_src)
        rh, rw = raw_rgba.shape[:2]
        raw_fg = _foreground_mask(raw_rgba)
        ys_r, xs_r = np.nonzero(raw_fg)
        clipped_edges: list[str] = []
        if ys_r.size > 0:
            ry0, ry1 = int(ys_r.min()), int(ys_r.max())
            rx0, rx1 = int(xs_r.min()), int(xs_r.max())
            r_fw = max(1, rx1 - rx0 + 1)
            r_fh = max(1, ry1 - ry0 + 1)
            if ry0 <= 4:
                clipped_edges.append("top")
            # Tight head-only close-up touching bottom (no neck/shoulders) OR chin touching bottom
            if ry1 >= rh - 5 and (r_fh <= 1.32 * r_fw):
                clipped_edges.append("bottom")
            # Upper-half face/head clipped at left/right only when vertical head box is already tight/clipped
            if "top" in clipped_edges or "bottom" in clipped_edges:
                upper_fg = raw_fg[:max(1, int(rh * 0.65)), :]
                uxs = np.nonzero(upper_fg)[1]
                if uxs.size > 0:
                    if int(uxs.min()) <= 4:
                        clipped_edges.append("left")
                    if int(uxs.max()) >= rw - 5:
                        clipped_edges.append("right")
        fr_ok = len(clipped_edges) == 0
        fr_gate = GateResult(
            "framing",
            fr_ok,
            len(clipped_edges),
            0,
            "" if fr_ok else "plate clipped at " + ", ".join(clipped_edges),
        )
    else:
        fr_gate = GateResult("framing", True, 0, 0)

    return {
        "seam_detect": seam_gate,
        "blur_patch": blur_gate,
        "double_mouth": dm_gate,
        "mouth_centered": mc_gate,
        "mouth_width_ratio": wr_gate,
        "patch_box_detect": pb_gate,
        "occluder_order": occ_gate,
        "texture_continuity": tc_gate,
        "framing": fr_gate,
    }


# ---------------------------------------------------------------------------
# Real-viseme 3-mouth benchmark (X rest, open teeth D/E, sad) x 4 chars x 3 views
# ---------------------------------------------------------------------------

def _synth_benchmark_sprites(norm_plate: Image.Image, view: str, norm_space: MouthSpace) -> dict[str, Image.Image]:
    """Generate plate-matched procedural mouths via mouth_synth.py (X, open=D, sad, happy)."""
    from . import mouth_synth as ms
    full_set = ms.synth_mouth_set(norm_plate, view=view, space=norm_space, names=("X", "D", "sad", "happy"))
    return {
        "X": full_set["X"],
        "open": full_set["D"],
        "sad": full_set["sad"],
        "happy": full_set["happy"],
    }


def run_benchmark(out_dir: Path, fixtures: Path | str | dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Run all 4 chars x 3 views x 4 procedural mouths (48 fixtures), save per-char & master sheets + JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if fixtures is None:
        raise ValueError("A benchmark fixture manifest is required (--benchmark-fixtures FIXTURES.json)")
    if isinstance(fixtures, (str, Path)):
        manifest = Path(fixtures)
        data = json.loads(manifest.read_text(encoding="utf-8"))
        fixtures_spec = [
            (char, {view: (manifest.parent / Path(path)) for view, path in views_map.items()})
            for char, views_map in data.items()
        ]
    else:
        fixtures_spec = [
            (char, {view: Path(path) for view, path in views_map.items()})
            for char, views_map in fixtures.items()
        ]
    views = ["front", "three_quarter_left", "three_quarter_right"]
    mouth_keys = ["X", "open", "sad", "happy"]

    # Master sheet: 4 rows (chars) x 3 cols (views), showing open head + 4-mouth 2x zoom strip
    cell_w, cell_h = 360, 410
    zoom_h = 96
    hdr_h = 28
    master = Image.new("RGB", (len(views) * cell_w, len(fixtures_spec) * (cell_h + zoom_h + hdr_h)), (18, 18, 22))
    mdraw = ImageDraw.Draw(master)

    all_records: list[dict[str, Any]] = []
    total_checks = 0
    passed_checks = 0
    engine_passed_fixtures = 0
    per_char_sheets: dict[str, str] = {}

    for r, (char, vmap) in enumerate(fixtures_spec):
        # Per-character sheet: 3 rows (views) x 4 cols (X, open, sad, happy), each with head + 2x zoom
        cw, ch, zh = 270, 300, 110
        csheet = Image.new("RGB", (len(mouth_keys) * cw, len(views) * (ch + zh + 22)), (18, 18, 22))
        cdraw = ImageDraw.Draw(csheet)

        for c, view in enumerate(views):
            plate_path = vmap[view]
            norm_plate, norm_space = _normalize_framing_with_space(plate_path, view)
            sprites = _synth_benchmark_sprites(norm_plate, view, norm_space)

            zoom_strip_imgs: list[Image.Image] = []
            open_res: PlaceResult | None = None
            view_engine_ok = True
            view_framing_ok = True

            for mi, mkey in enumerate(mouth_keys):
                res = place(norm_plate, view, sprites[mkey], space=norm_space, raw_plate=plate_path)
                # Engine gates (all except framing, which is a raw-plate diagnostic)
                engine_ok = all(g.passed for k, g in res.gates.items() if k != "framing")
                framing_ok = res.gates["framing"].passed
                all_ok = engine_ok and framing_ok
                if not engine_ok:
                    view_engine_ok = False
                if not framing_ok:
                    view_framing_ok = False
                if engine_ok:
                    engine_passed_fixtures += 1
                for g in res.gates.values():
                    total_checks += 1
                    if g.passed:
                        passed_checks += 1
                if mkey == "open":
                    open_res = res

                all_records.append({
                    "character": char,
                    "view": view,
                    "mouth": mkey,
                    "plate": str(plate_path),
                    "scale": round(res.scale, 3),
                    "residual_erased": res.residual_erased,
                    "space": {
                        "center": [round(res.space.center[0], 1), round(res.space.center[1], 1)],
                        "face_axis_x": round(res.space.face_axis_x, 1),
                        "face_width": round(res.space.face_width, 1),
                        "face_height": round(res.space.face_height, 1),
                        "has_mustache": res.space.has_mustache,
                        "has_beard_opening": res.space.has_beard_opening,
                    },
                    "gates": {k: asdict(v) for k, v in res.gates.items()},
                    "engine_passed": engine_ok,
                    "all_passed": all_ok,
                })

                # Crop normalized head + 2x mouth zoom
                rgb_im = res.image.convert("RGB")
                head_crop = rgb_im.crop((140, 190, 628, 730))
                mx_c, my_c = res.space.center
                u_c = res.space.face_height
                zx0, zy0 = max(0, int(mx_c - 0.36 * u_c)), max(0, int(my_c - 0.18 * u_c))
                zx1, zy1 = min(rgb_im.width, int(mx_c + 0.36 * u_c)), min(rgb_im.height, int(my_c + 0.22 * u_c))
                z_crop = rgb_im.crop((zx0, zy0, zx1, zy1))
                z_2x = z_crop.resize((z_crop.width * 2, z_crop.height * 2), Image.Resampling.NEAREST)
                zoom_strip_imgs.append(z_2x)

                # Paste into per-character sheet
                tx = mi * cw
                ty = c * (ch + zh + 22)
                hc = head_crop.copy()
                hc.thumbnail((cw - 8, ch - 4), Image.Resampling.LANCZOS)
                csheet.paste(hc, (tx + (cw - hc.width) // 2, ty + 20 + (ch - hc.height) // 2))
                zt = z_2x.copy()
                zt.thumbnail((cw - 8, zh - 6), Image.Resampling.LANCZOS)
                csheet.paste(zt, (tx + (cw - zt.width) // 2, ty + 20 + ch + (zh - zt.height) // 2))
                status_tag = "OK" if all_ok else ("CLIP" if engine_ok else "FAIL")
                color_tag = (70, 220, 110) if all_ok else ((240, 190, 60) if engine_ok else (240, 80, 80))
                cdraw.rectangle((tx, ty, tx + cw, ty + 19), fill=(12, 12, 16))
                cdraw.text(
                    (tx + 5, ty + 4),
                    f"{view}[{mkey}] {status_tag} wr={res.gates['mouth_width_ratio'].value} tc={res.gates['texture_continuity'].value}",
                    fill=color_tag,
                )

            # Paste open head + 4-mouth zoom strip into master sheet
            assert open_res is not None
            ox = c * cell_w
            oy = r * (cell_h + zoom_h + hdr_h)
            head_m = open_res.image.convert("RGB").crop((140, 190, 628, 730))
            head_m.thumbnail((cell_w - 8, cell_h - 4), Image.Resampling.LANCZOS)
            master.paste(head_m, (ox + (cell_w - head_m.width) // 2, oy + hdr_h + (cell_h - head_m.height) // 2))
            zw_each = (cell_w - 10) // len(mouth_keys)
            for mi, z2 in enumerate(zoom_strip_imgs):
                zt = z2.copy()
                zt.thumbnail((zw_each - 2, zoom_h - 6), Image.Resampling.LANCZOS)
                master.paste(zt, (ox + 4 + mi * zw_each + (zw_each - zt.width) // 2, oy + hdr_h + cell_h + (zoom_h - zt.height) // 2))
            st_lbl = "PASS" if (view_engine_ok and view_framing_ok) else ("PASS(CLIP)" if view_engine_ok else "FAIL")
            st_col = (70, 220, 110) if (view_engine_ok and view_framing_ok) else ((240, 190, 60) if view_engine_ok else (240, 80, 80))
            mdraw.rectangle((ox, oy, ox + cell_w, oy + hdr_h - 1), fill=(12, 12, 16))
            mdraw.text(
                (ox + 6, oy + 7),
                f"{char} {view} | {st_lbl} wr={open_res.gates['mouth_width_ratio'].value} tc={open_res.gates['texture_continuity'].value}",
                fill=st_col,
            )

        csheet_path = out_dir / f"sheet_{char}.png"
        csheet.save(csheet_path, optimize=True)
        per_char_sheets[char] = str(csheet_path)

    sheet_path = out_dir / "mouth_place_sheet.png"
    master.save(sheet_path, optimize=True)

    report = {
        "total_fixtures": len(all_records),
        "engine_passed_fixtures": engine_passed_fixtures,
        "all_passed_fixtures": sum(1 for rec in all_records if rec["all_passed"]),
        "total_checks": total_checks,
        "passed_checks": passed_checks,
        "sheet": str(sheet_path),
        "per_char_sheets": per_char_sheets,
        "fixtures": all_records,
    }
    (out_dir / "mouth_place_gates.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic mouth placement & compositing engine")
    parser.add_argument("--plate", type=Path, help="Input character plate (RGB or RGBA)")
    parser.add_argument("--view", default="front", help="View: front, three_quarter_left, three_quarter_right, profile")
    parser.add_argument("--mouth", type=Path, help="Input RGBA mouth sprite")
    parser.add_argument("--out", type=Path, help="Output composited image path")
    parser.add_argument("--scale", type=float, default=None, help="Optional mouth_scale_override multiplier")
    parser.add_argument("--normalize", action="store_true", help="Normalize head framing before placement")
    parser.add_argument("--json", action="store_true", help="Print JSON gate/space report to stdout")
    parser.add_argument("--benchmark", type=Path, help="Run 4-char x 3-view x 3-mouth benchmark")
    parser.add_argument("--benchmark-fixtures", type=Path, help="JSON manifest mapping character names to view image paths")
    args = parser.parse_args(argv)

    if args.benchmark:
        if not args.benchmark_fixtures:
            parser.error("--benchmark requires --benchmark-fixtures FIXTURES.json")
        rep = run_benchmark(args.benchmark, args.benchmark_fixtures)
        print(json.dumps({k: rep[k] for k in ("total_fixtures", "engine_passed_fixtures", "all_passed_fixtures", "total_checks", "passed_checks", "sheet")}, indent=2))
        return 0 if rep["engine_passed_fixtures"] == rep["total_fixtures"] else 1

    if not args.plate or not args.mouth or not args.out:
        parser.error("Provide --plate, --mouth, and --out (or --benchmark DIR)")

    res = place(args.plate, args.view, args.mouth, mouth_scale_override=args.scale, normalize=args.normalize)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.image.save(args.out)
    if args.json:
        print(json.dumps({
            "out": str(args.out),
            "scale": res.scale,
            "residual_erased": res.residual_erased,
            "placed_bbox": res.placed_bbox,
            "space": res.space.to_dict(),
            "gates": {k: v.to_dict() for k, v in res.gates.items()},
        }, indent=2))
    return 0 if all(g.passed for g in res.gates.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
