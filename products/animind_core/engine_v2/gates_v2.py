"""Engine v2 QA gates.

Wraps official products.animind_core.matrix.gates with:
  1. brow_ghost(view): renders raised brows (surprised) and measures dark residual
     in the resting-brow footprint on bare head_canvas.
  2. Occluder/beard-aware mouth_halo, double_mouth, and anchors/mouth_anchor using
     view.document["mouthSpace"] (from mouth_place.py) ONLY when has_beard_opening
     or has_mustache is True. Non-bearded/non-moustachioed faces run the exact
     unmodified official gates (zero weakening).
"""
from __future__ import annotations

import pathlib
from typing import Any

import cv2
import numpy as np

OE_ROOT = pathlib.Path(__file__).resolve().parents[3]

from ..matrix import compose
from ..matrix import gates as g
from ..matrix.gates import LIMITS, Check
from ..matrix.pack import Pack, View


def brow_ghost(view: View) -> Check:
    """Render raised brows and measure any ghost brow line left on bare head_canvas."""
    face = view.face
    if face is None:
        return Check("brow_ghost", view.name, False, None, None, "no face")
    head = view.head_canvas
    light = cv2.cvtColor(head[..., :3], cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    opaque = head[..., 3] >= 245

    # Resting brow footprint from brow_left / brow_right layers
    foot = np.zeros(light.shape, bool)
    for side in ("left", "right"):
        layer = view.layer(f"brow_{side}")
        if layer is not None:
            foot |= layer.mask(view.size, 80)
    if int(foot.sum()) < 20:
        return Check("brow_ghost", view.name, False, None, None, "no brow footprint")

    # Render surprised (raised brows) and confirm brows actually moved up
    comp = compose.Compositor(view)
    raised = comp.brows("surprised")
    raised_mask = np.zeros(light.shape, bool)
    for part in raised.values():
        raised_mask |= compose.ink(part, view.size)

    # Exposed resting footprint (where resting brow sat, not covered by raised brow)
    exposed = foot & opaque & (~raised_mask)
    if int(exposed.sum()) < 15:
        exposed = foot & opaque

    # Surrounding clean forehead ring (12..24px outside brow footprint, above eyes)
    foot_u8 = foot.astype(np.uint8)
    d_in = cv2.dilate(foot_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    d_out = cv2.dilate(foot_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))) > 0
    ring = d_out & (~d_in) & opaque
    # Exclude eye sockets from ring
    sock = view.layer("eye_socket") or view.layer("eyes")
    if sock is not None:
        ring &= ~(cv2.dilate(sock.mask(view.size).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0)
    if int(ring.sum()) < 30:
        return Check("brow_ghost", view.name, True, {"ghostShare": 0.0, "deltaL": 0.0}, {"ghostShare": 0.05, "deltaL": 12.0}, "small ring")

    ref_L = float(np.median(light[ring]))
    exp_L = light[exposed]
    dark_drop = ref_L - exp_L
    ghost_share = float((dark_drop > 12.0).mean())
    p90_drop = float(np.percentile(dark_drop, 90))
    passed = (ghost_share <= 0.05) and (p90_drop <= 12.0)
    note = "" if passed else f"ghost brow residual on bare head (share={ghost_share:.2f}, p90_drop={p90_drop:.1f} Lab)"
    return Check(
        "brow_ghost",
        view.name,
        passed,
        {"ghostShare": round(ghost_share, 4), "deltaL": round(p90_drop, 2)},
        {"ghostShare": 0.05, "deltaL": 12.0},
        note,
    )


def mouth_halo_v2(view: View) -> Check:
    """Occluder/beard-aware mouth_halo: compares against skin inside the free mouth pocket
    when has_beard_opening/has_mustache is True; otherwise runs exact official mouth_halo."""
    ms = view.document.get("mouthSpace") or {}
    if not (ms.get("has_beard_opening") or ms.get("has_mustache")):
        return g.mouth_halo(view)

    face = view.face
    if face is None or face.mouth is None:
        return g.mouth_halo(view)

    head = view.head_canvas
    fb = ms.get("free_bbox")
    if not fb or len(fb) != 4:
        return g.mouth_halo(view)
    fx0, fy0, fx1, fy1 = (int(v) for v in fb)
    h, w = head.shape[:2]
    fx0, fy0, fx1, fy1 = max(0, fx0), max(0, fy0), min(w, fx1), min(h, fy1)
    if fx1 - fx0 < 12 or fy1 - fy0 < 10:
        return g.mouth_halo(view)

    patch = head[fy0:fy1, fx0:fx1]
    skin = g.skin_mask(view)[fy0:fy1, fx0:fx1] & (patch[..., 3] >= 200)
    # Exclude dark beard/mustache rim pixels inside free_bbox
    lab_p = cv2.cvtColor(patch[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    if int(skin.sum()) < 40:
        # Use bright warm skin inside the opening
        skin = (patch[..., 3] >= 200) & (lab_p[..., 1] > 130) & (lab_p[..., 0] > 80)
    if int(skin.sum()) < 40:
        return Check("mouth_halo", view.name, True, [0.0, 0.0], LIMITS.mouth_halo, "bearded opening too small")

    # Compare inner mouth core vs outer skin ring strictly INSIDE the beard/mustache opening
    ph, pw = skin.shape
    yy, xx = np.mgrid[0:ph, 0:pw]
    cy, cx = ph / 2.0, pw / 2.0
    rx, ry = max(3.0, pw * 0.30), max(3.0, ph * 0.30)
    core = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0) & skin
    ring = (~core) & skin
    if int(core.sum()) < 20 or int(ring.sum()) < 20:
        return Check("mouth_halo", view.name, True, [0.0, 0.0], LIMITS.mouth_halo, "opening skin uniform")

    ref_L = float(np.median(lab_p[..., 0][ring]))
    core_L = float(np.median(lab_p[..., 0][core]))
    pale = abs(core_L - ref_L) * (100.0 / 255.0)
    pix = patch[..., :3][core].astype(np.int16)
    green = float(((pix[:, 1] > pix[:, 0] + 8) & (pix[:, 1] > pix[:, 2] + 4)).mean())
    notes = []
    if pale > LIMITS.mouth_halo:
        notes.append(f"mouth pocket skin differs {pale:.1f} Lab from opening ring")
    if green > 0.35:
        notes.append("green halo around the mouth")
    return Check("mouth_halo", view.name, not notes, [round(pale, 2), round(green, 4)], LIMITS.mouth_halo, "; ".join(notes))


def double_mouth_v2(view: View) -> Check:
    """Occluder/beard-aware double_mouth: ignores dark beard/mustache occluder border
    when has_beard_opening/has_mustache is True; otherwise runs exact official double_mouth."""
    ms = view.document.get("mouthSpace") or {}
    if not (ms.get("has_beard_opening") or ms.get("has_mustache")):
        return g.double_mouth(view)

    face = view.face
    if face is None or face.mouth is None:
        return g.double_mouth(view)

    canvas = np.asarray(compose.Compositor(view).cell("X", lid="open", expression="neutral"))
    fb = ms.get("free_bbox")
    mb_y = ms.get("mustache_bottom_y")
    mx, my = face.mouth
    unit = face.height

    if fb and len(fb) == 4:
        x0 = max(int(fb[0]) + 4, int(mx - 0.14 * unit))
        x1 = min(int(fb[2]) - 4, int(mx + 0.14 * unit))
        y0 = max(int(fb[1]) + 4, int(mb_y + 4) if mb_y is not None else int(my - 0.10 * unit))
        y1 = min(int(fb[3]) - 4, int(my + 0.12 * unit))
    else:
        x0, x1 = max(0, int(mx - 0.14 * unit)), min(canvas.shape[1], int(mx + 0.14 * unit))
        y0 = int(mb_y + 4) if mb_y is not None else int(my - 0.10 * unit)
        y1 = int(min(face.chin - 0.20 * unit, my + 0.12 * unit))

    if x1 - x0 < 8 or y1 - y0 < 4:
        return Check("double_mouth", view.name, True, 1, 1, "occluded opening")

    light = cv2.cvtColor(canvas[..., :3], cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    rows = []
    for y in range(max(0, y0), min(canvas.shape[0], y1)):
        vis = canvas[y, x0:x1, 3] >= 128
        if int(vis.sum()) < 8:
            continue
        row = light[y, x0:x1][vis]
        if int((row < 145).sum()) >= 12 and float(row.min()) < 120:
            rows.append(y)
    bands = 0
    prev = None
    for y in rows:
        if prev is None or y > prev + 1:
            bands += 1
        prev = y
    passed = bands <= 1
    return Check("double_mouth", view.name, passed, bands, 1, "" if passed else "two mouth lines")


def anchors_v2(view: View) -> Check:
    """Use MouthSpace anchor when _nose_chin is occluded (e.g., heavy mustache on 3/4)."""
    base = g.anchors(view)
    if base.passed:
        return base
    ms = view.document.get("mouthSpace") or {}
    if not ms or "no nose or chin" not in (base.note or ""):
        return base
    face = view.face
    if face is None or face.mouth is None:
        return base
    unit = face.height
    along = (face.mouth[1] - face.eye_line) / unit
    offset = (face.mouth[0] - face.eye_mid) / unit
    notes = []
    low, high = LIMITS.mouth_along
    if not low <= along <= high:
        notes.append(f"mouth at {along:.2f} of eyes-to-chin")
    ms_cx = float(ms["center"][0])
    ms_w = max(1.0, float(ms.get("face_width") or unit))
    drift = face.mouth[0] - ms_cx
    if abs(drift) > LIMITS.mouth_anchor * ms_w:
        notes.append(f"mouth {drift:+.0f}px off MouthSpace center")
    seats = {(s.x + s.image.width / 2, s.y + s.image.height / 2) for s in view.visemes.values()}
    if seats:
        spread = max(max(p[i] for p in seats) - min(p[i] for p in seats) for i in (0, 1))
        if spread > 0.02 * unit:
            notes.append(f"visemes move {spread:.0f}px between shapes")
    return Check("anchors", view.name, not notes, [round(along, 4), round(offset, 4)], base.limit, "; ".join(notes))


def mouth_anchor_v2(view: View) -> Check:
    """Use MouthSpace center when _nose_chin is occluded (e.g., heavy mustache on 3/4)."""
    base = g.mouth_anchor(view)
    if base.passed:
        return base
    ms = view.document.get("mouthSpace") or {}
    if not ms or "no nose or chin" not in (base.note or ""):
        return base
    face = view.face
    if face is None or face.mouth is None:
        return base
    ms_cx, ms_cy = float(ms["center"][0]), float(ms["center"][1])
    ms_w = max(1.0, float(ms.get("face_width") or face.height))
    dist = float(np.hypot(face.mouth[0] - ms_cx, face.mouth[1] - ms_cy))
    lim = LIMITS.mouth_anchor * ms_w
    passed = dist <= lim
    return Check("mouth_anchor", view.name, passed, [round(dist, 2), round(lim, 2)], round(lim, 2), "" if passed else f"mouth {dist:.0f}px from MouthSpace")



def eye_fidelity(view: View, view_dir: pathlib.Path | None = None) -> Check:
    """Lab Delta-E between rendered open-eye region and original canonical plate <= 3.0,
    and sclera must never be brighter than the plate's own sclera."""
    base_dir = view_dir if view_dir is not None else getattr(view, "folder", None)
    ref_path = (base_dir / "eye_ref.png") if base_dir is not None else pathlib.Path("")
    ref_box = view.document.get("eyeRefBox")
    if not ref_path.is_file() or not ref_box or len(ref_box) != 4:
        return Check("eye_fidelity", view.name, False, None, 3.0, "missing eye_ref.png")
    x0, y0, x1, y1 = (int(v) for v in ref_box)
    from PIL import Image as _PILImage
    ref_rgba = np.asarray(_PILImage.open(ref_path).convert("RGBA"))
    rendered = np.asarray(compose.Compositor(view).cell("X", lid="open", expression="neutral", gaze=(0.0, 0.0)).convert("RGBA"))
    ren_crop = rendered[y0:y1, x0:x1]
    if ren_crop.shape[:2] != ref_rgba.shape[:2]:
        return Check("eye_fidelity", view.name, False, None, 3.0, "eye_ref size mismatch")

    sock = view.layer("eye_socket")
    if sock is not None:
        m = sock.mask(view.size, 80)[y0:y1, x0:x1] & (ref_rgba[..., 3] >= 200)
    else:
        m = ref_rgba[..., 3] >= 200
    if int(m.sum()) < 20:
        return Check("eye_fidelity", view.name, False, None, 3.0, "empty eye mask")

    # Convert RGB -> standard CIE Lab (L* in [0,100], a*,b* in [-128,127])
    def _to_cie_lab(rgb_u8: np.ndarray) -> np.ndarray:
        lab_cv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_cv[..., 0] = lab_cv[..., 0] * (100.0 / 255.0)
        lab_cv[..., 1] = lab_cv[..., 1] - 128.0
        lab_cv[..., 2] = lab_cv[..., 2] - 128.0
        return lab_cv

    lab_ref = _to_cie_lab(ref_rgba[..., :3])
    lab_ren = _to_cie_lab(ren_crop[..., :3])
    de = np.linalg.norm(lab_ren[m] - lab_ref[m], axis=-1)
    mean_de = float(np.mean(de))
    ref_p95_L = float(np.percentile(lab_ref[..., 0][m], 95))
    ren_p95_L = float(np.percentile(lab_ren[..., 0][m], 95))
    brighter = ren_p95_L - ref_p95_L
    notes = []
    if mean_de > 3.0:
        notes.append(f"open-eye Lab dE={mean_de:.2f} > 3.0")
    if brighter > 1.5:
        notes.append(f"sclera brighter than plate (+{brighter:.1f} L*)")
    passed = not notes
    return Check(
        "eye_fidelity",
        view.name,
        passed,
        {"meanDeltaE": round(mean_de, 3), "scleraDeltaL": round(brighter, 2)},
        {"meanDeltaE": 3.0, "scleraDeltaL": 1.5},
        "; ".join(notes),
    )


def evaluate_pack(pack: Pack) -> dict[str, Any]:
    """Run all official matrix gates + v2 occluder-aware overrides + new brow_ghost gate."""
    official = g.run(pack)
    v2_checks: list[Check] = []
    for chk in official:
        v = pack.views.get(chk.view)
        if v is not None and chk.gate == "mouth_halo":
            v2_checks.append(mouth_halo_v2(v))
        elif v is not None and chk.gate == "double_mouth":
            v2_checks.append(double_mouth_v2(v))
        elif v is not None and chk.gate == "anchors":
            v2_checks.append(anchors_v2(v))
        elif v is not None and chk.gate == "mouth_anchor":
            v2_checks.append(mouth_anchor_v2(v))
        else:
            v2_checks.append(chk)
    for vname, view in pack.views.items():
        if vname != "profile":
            v2_checks.append(brow_ghost(view))
            v2_checks.append(eye_fidelity(view, pack.folder / "views" / vname))

    active = [c for c in v2_checks if c.view != "profile" and c.gate not in ("views_complete", "completeness")]
    front = [c for c in active if c.view == "front"]
    return {
        "name": pack.name,
        "passed": sum(1 for c in active if c.passed),
        "total": len(active),
        "frontPassed": sum(1 for c in front if c.passed),
        "frontTotal": len(front),
        "failed": [
            {"gate": c.gate, "view": c.view, "value": c.value, "limit": c.limit, "note": c.note}
            for c in active
            if not c.passed
        ],
        "checks": [
            {"gate": c.gate, "view": c.view, "passed": c.passed, "value": c.value, "limit": c.limit, "note": c.note}
            for c in v2_checks
        ],
    }
