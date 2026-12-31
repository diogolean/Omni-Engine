"""Deterministic gates. Reuses live qa/frameqa and the seam, blur and double-mouth checks."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from products.animind_core import frameqa, qa

# Same limits as Omni-Engine #130 isolated.seam_detect_score / blur_patch_score.
SEAM_STEP = 14.0
SEAM_SPAN = 0.22
BLUR_RATIO = 0.45


def optional_matrix_gates() -> dict[str, Any]:
    """Call matrix gates when that package is on the branch. Live core does not ship it."""
    try:
        from products.animind_core.matrix import gates as matrix_gates  # noqa: PLC0415
    except ImportError:
        return {"available": False, "source": "matrix.gates absent on this branch"}
    names = [name for name in ("seam_detect", "blur_patch", "double_mouth", "brows") if hasattr(matrix_gates, name)]
    return {"available": True, "source": "products.animind_core.matrix.gates", "checks": names}


def pack_gates(skin: Path | None) -> dict[str, Any]:
    if skin is None or not skin.is_dir():
        return {"ran": False, "reason": "no pack"}
    report = qa.run(skin)
    return {
        "ran": True,
        "score": report.get("score"),
        "doubleMouth": (report.get("gates") or {}).get("doubleMouth"),
        "failed": qa.approval_failures(skin),
    }


def frame_gates(mp4: Path, trace: dict[str, Any] | None) -> dict[str, Any]:
    if not trace:
        return {"ran": False, "reason": "no frame trace"}
    # frameqa.check expects boxes/size/frames. The saved render trace already has them.
    result = frameqa.check(mp4, trace)
    double = []
    for i, frame in enumerate(trace.get("frames") or []):
        for mouth in frame.get("mouths") or []:
            if int(mouth.get("layers") or 0) != 1:
                double.append({"frame": i, "layers": mouth.get("layers"), "char": mouth.get("char")})
    return {
        "ran": True,
        "pass": bool(result.get("pass")) and not double,
        "badFrames": result.get("badFrames"),
        "examples": (result.get("examples") or [])[:6],
        "doubleMouthLayers": double[:8],
    }


def _skin(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    return (lab[..., 0] > 70) & (lab[..., 1] > 128) & (lab[..., 2] > 128)


def seam_score(rgb: np.ndarray, face: dict[str, float], mouth: list[int]) -> dict[str, Any]:
    """Straight luminance step across face skin. Adapted from #130 seam_detect_score."""
    light = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    skin = cv2.erode(_skin(rgb).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    unit = max(8.0, float(face.get("height") or rgb.shape[0] * 0.4))
    ignore = np.zeros(skin.shape, bool)
    ignore[max(0, mouth[1] - 4):min(skin.shape[0], mouth[3] + 4), max(0, mouth[0] - 4):min(skin.shape[1], mouth[2] + 4)] = True
    skin &= ~ignore
    y0 = max(4, int(face.get("eyeY", rgb.shape[0] * 0.35) - 0.42 * unit))
    y1 = min(light.shape[0] - 4, int(face.get("chin", rgb.shape[0] * 0.7) - 0.10 * unit))
    x0 = max(4, int(face.get("eyeX", rgb.shape[1] * 0.5) - 0.42 * unit))
    x1 = min(light.shape[1] - 4, int(face.get("eyeX", rgb.shape[1] * 0.5) + 0.42 * unit))
    span = max(12, int(SEAM_SPAN * unit))
    hits: list[str] = []
    gap = 4
    if y1 > y0 and x1 > x0:
        for y in range(y0, y1):
            step = np.abs(light[y + gap, x0:x1] - light[y - gap, x0:x1])
            live = skin[y, x0:x1]
            flagged = live & (step >= SEAM_STEP)
            if int(live.sum()) >= span and int(flagged.sum()) >= 0.55 * int(live.sum()):
                hits.append(f"row {y}")
                break
        for x in range(x0, x1):
            step = np.abs(light[y0:y1, x + gap] - light[y0:y1, x - gap])
            live = skin[y0:y1, x]
            flagged = live & (step >= SEAM_STEP)
            if int(live.sum()) >= span and int(flagged.sum()) >= 0.55 * int(live.sum()):
                hits.append(f"col {x}")
                break
    return {"pass": not hits, "hits": hits}


def blur_score(rgb: np.ndarray, face: dict[str, float], mouth: list[int]) -> dict[str, Any]:
    """Mouth skin softer than the cheek. Adapted from #130 blur_patch_score."""
    light = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(light, cv2.CV_32F)
    unit = max(8.0, float(face.get("height") or rgb.shape[0] * 0.4))
    mx = (mouth[0] + mouth[2]) / 2.0
    my = (mouth[1] + mouth[3]) / 2.0
    skin = _skin(rgb)
    mouth_m = np.zeros(light.shape, bool)
    mouth_m[max(0, int(my - 0.08 * unit)):int(my + 0.10 * unit), max(0, int(mx - 0.16 * unit)):int(mx + 0.16 * unit)] = True
    mouth_m &= skin
    cheek = np.zeros(light.shape, bool)
    cheek[max(0, int(my - 0.06 * unit)):int(my + 0.12 * unit), max(0, int(mx - 0.38 * unit)):int(mx - 0.20 * unit)] = True
    cheek[max(0, int(my - 0.06 * unit)):int(my + 0.12 * unit), max(0, int(mx + 0.20 * unit)):int(mx + 0.38 * unit)] = True
    cheek &= skin
    if int(mouth_m.sum()) < 30 or int(cheek.sum()) < 30:
        return {"pass": True, "ratio": None, "reason": "region too small"}
    ratio = float(lap[mouth_m].var()) / max(float(lap[cheek].var()), 1e-3)
    return {"pass": ratio >= BLUR_RATIO, "ratio": round(ratio, 3)}


def tone_blocks(rgb: np.ndarray) -> dict[str, Any]:
    """Axis-aligned flat rectangles that are not the drawn cel shade."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    hits = 0
    step = max(8, min(h, w) // 12)
    for y in range(0, h - step, step):
        for x in range(0, w - step, step):
            patch = gray[y:y + step, x:x + step]
            if patch.size and float(patch.std()) < 1.2 and 18 < float(patch.mean()) < 240:
                border = np.concatenate([
                    gray[max(0, y - 1), x:x + step],
                    gray[min(h - 1, y + step), x:x + step],
                ])
                if border.size and abs(float(border.mean()) - float(patch.mean())) > 28:
                    hits += 1
    return {"pass": hits < 3, "hits": hits}


def regional_sharpness(sample: np.ndarray, reference: np.ndarray | None) -> dict[str, Any]:
    """Rendered region must not be much softer than the approved art."""
    def sharp(img: np.ndarray) -> float:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return float(cv2.Laplacian(gray, cv2.CV_32F).var())

    sample_s = sharp(sample)
    if reference is None:
        return {"pass": sample_s >= 8.0, "sample": round(sample_s, 2), "reference": None}
    ref = cv2.resize(reference, (sample.shape[1], sample.shape[0]), interpolation=cv2.INTER_NEAREST)
    ref_s = sharp(ref)
    ratio = sample_s / max(ref_s, 1e-3)
    return {"pass": ratio >= 0.35, "sample": round(sample_s, 2), "reference": round(ref_s, 2), "ratio": round(ratio, 3)}


def face_from_trace(frame: dict[str, Any] | None) -> tuple[dict[str, float], list[int]]:
    faces = (frame or {}).get("faces") or []
    mouths = (frame or {}).get("mouths") or []
    face = faces[0] if faces else {}
    mouth = (mouths[0] or {}).get("box") if mouths else None
    puppet = face.get("puppet") or {}
    eyes = face.get("eyes") or []
    eye_x = float(eyes[0]["iris"][0]) if eyes and eyes[0].get("iris") else float(puppet.get("x") or 0)
    eye_y = float((face.get("humanEyes") or {}).get("lidY") or (eyes[0]["iris"][1] if eyes and eyes[0].get("iris") else 0))
    height = float(puppet.get("h") or 180)
    chin = eye_y + 0.42 * height
    box = [int(v) for v in (mouth or [eye_x - 12, eye_y + 20, eye_x + 12, eye_y + 32])]
    return {"eyeX": eye_x, "eyeY": eye_y, "chin": chin, "height": height}, box


def inspect_frame(image: Image.Image, frame_trace: dict[str, Any] | None, reference: Image.Image | None) -> dict[str, Any]:
    rgb = np.asarray(image.convert("RGB"))
    face, mouth = face_from_trace(frame_trace)
    ref = np.asarray(reference.convert("RGB")) if reference is not None else None
    checks = {
        "seam": seam_score(rgb, face, mouth),
        "blur": blur_score(rgb, face, mouth),
        "toneBlocks": tone_blocks(rgb),
        "sharpness": regional_sharpness(rgb, ref),
    }
    return {"pass": all(item.get("pass") for item in checks.values()), "checks": checks}
