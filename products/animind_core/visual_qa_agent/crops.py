"""Sample frames and cut 2x/4x zooms of mouth, brows, neck, edges and the turn."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REGIONS = ("mouth", "brows", "neck", "edges", "turn")
ZOOMS = (2, 4)


def load_trace(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def sample_indices(trace: dict[str, Any] | None, frame_count: int) -> list[int]:
    """A few frames: start, speech, a view change, and the end. Not the whole film."""
    if frame_count <= 0:
        return []
    picks = {0, frame_count - 1, frame_count // 2}
    frames = (trace or {}).get("frames") or []
    speech = (trace or {}).get("speech") or []
    fps = float((trace or {}).get("fps") or 24)
    for beat in speech[:3]:
        picks.add(min(frame_count - 1, max(0, int(float(beat.get("start") or 0) * fps))))
    previous = None
    for i, frame in enumerate(frames):
        views = tuple(sorted({str(m.get("view")) for m in frame.get("mouths") or []}))
        if previous is not None and views and views != previous:
            picks.add(i)
            break
        if views:
            previous = views
    return sorted(i for i in picks if 0 <= i < frame_count)


def _box(raw: Any, pad: int, w: int, h: int) -> tuple[int, int, int, int] | None:
    if not raw or len(raw) < 4:
        return None
    x0, y0, x1, y1 = (int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return x0, y0, x1, y1


def region_boxes(frame_trace: dict[str, Any] | None, size: tuple[int, int]) -> dict[str, tuple[int, int, int, int]]:
    """Boxes from the render trace. Missing boxes fall back to the frame centre."""
    w, h = size
    faces = (frame_trace or {}).get("faces") or []
    mouths = (frame_trace or {}).get("mouths") or []
    face = faces[0] if faces else {}
    mouth = mouths[0] if mouths else {}
    puppet = face.get("puppet") or {}
    px, py = int(puppet.get("x") or w // 2), int(puppet.get("y") or h // 2)
    pw, ph = int(puppet.get("w") or w // 3), int(puppet.get("h") or h // 2)
    # Trace mouth boxes are a few pixels wide. Pad from the face, or the zoom is noise.
    mouth_pad = max(28, ph // 8)
    brow_pad = max(16, ph // 14)
    boxes = {
        "mouth": _box(mouth.get("box"), mouth_pad, w, h),
        "brows": _box(face.get("browBox") or face.get("forehead"), brow_pad, w, h),
        "neck": _box([px - pw // 6, py + ph // 8, px + pw // 6, py + ph // 3], 8, w, h),
        "edges": _box([px - pw // 2, py - ph // 2, px + pw // 2, py + ph // 2], 4, w, h),
        "turn": _box([px - pw // 3, py - ph // 3, px + pw // 3, py + ph // 6], 8, w, h),
    }
    fallback = (w // 4, h // 4, 3 * w // 4, 3 * h // 4)
    return {name: box or fallback for name, box in boxes.items()}


def zoom_crop(image: Image.Image, box: tuple[int, int, int, int], zoom: int) -> Image.Image:
    crop = image.crop(box)
    return crop.resize((crop.width * zoom, crop.height * zoom), Image.Resampling.NEAREST)


def frame_count(mp4: Path) -> int:
    import cv2

    cap = cv2.VideoCapture(str(mp4))
    try:
        counted = 0
        while True:
            ok, _frame = cap.read()
            if not ok:
                break
            counted += 1
    finally:
        cap.release()
    return counted


def extract_frame(mp4: Path, index: int) -> Image.Image:
    """Decode up to ``index``. OpenCV seek misses the last frame on these MP4s."""
    import cv2

    cap = cv2.VideoCapture(str(mp4))
    frame = None
    try:
        for _ in range(index + 1):
            ok, frame = cap.read()
            if not ok:
                frame = None
                break
    finally:
        cap.release()
    if frame is None:
        raise RuntimeError(f"frame {index} missing in {mp4}")
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def write_crops(
    mp4: Path,
    dest: Path,
    trace: dict[str, Any] | None,
    reference: Path | None,
) -> list[dict[str, Any]]:
    dest.mkdir(parents=True, exist_ok=True)
    count = frame_count(mp4)
    if trace and trace.get("frames"):
        count = min(count, len(trace["frames"]))
    written: list[dict[str, Any]] = []
    ref_img = Image.open(reference).convert("RGB") if reference and reference.is_file() else None
    for index in sample_indices(trace, count):
        frame = extract_frame(mp4, index)
        frame_trace = None
        if trace and index < len(trace.get("frames") or []):
            frame_trace = trace["frames"][index]
        boxes = region_boxes(frame_trace, frame.size)
        for region, box in boxes.items():
            for zoom in ZOOMS:
                crop = zoom_crop(frame, box, zoom)
                path = dest / f"f{index:04d}_{region}_{zoom}x.png"
                crop.save(path)
                item = {"frame": index, "region": region, "zoom": zoom, "path": str(path), "box": list(box)}
                if ref_img is not None and region in {"mouth", "brows", "neck", "turn"}:
                    ref_box = _fit_box(ref_img.size, region)
                    ref_path = dest / f"ref_{region}_{zoom}x.png"
                    if not ref_path.exists():
                        zoom_crop(ref_img, ref_box, zoom).save(ref_path)
                    item["reference"] = str(ref_path)
                written.append(item)
    return written


def _fit_box(size: tuple[int, int], region: str) -> tuple[int, int, int, int]:
    w, h = size
    if region == "mouth":
        return w // 4, h // 2, 3 * w // 4, 3 * h // 4
    if region == "brows":
        return w // 5, h // 8, 4 * w // 5, h // 3
    if region == "neck":
        return w // 4, 2 * h // 3, 3 * w // 4, h - 1
    return w // 8, h // 10, 7 * w // 8, 9 * h // 10


def contact_sheet(crops: list[dict[str, Any]], dest: Path, limit: int = 12) -> Path:
    """One sheet the vision judge can read. Reference sits beside the sample when present."""
    chosen = [c for c in crops if c["zoom"] == 4][:limit]
    tiles: list[Image.Image] = []
    for item in chosen:
        sample = Image.open(item["path"]).convert("RGB")
        if item.get("reference"):
            ref = Image.open(item["reference"]).convert("RGB")
            ref = ref.resize(sample.size, Image.Resampling.NEAREST)
            tile = Image.new("RGB", (sample.width * 2 + 8, sample.height), (20, 20, 20))
            tile.paste(ref, (0, 0))
            tile.paste(sample, (sample.width + 8, 0))
        else:
            tile = sample
        tile.thumbnail((480, 280))
        tiles.append(tile)
    if not tiles:
        raise RuntimeError("no crops to judge")
    width = max(t.width for t in tiles)
    height = sum(t.height + 6 for t in tiles)
    sheet = Image.new("RGB", (width, height), (12, 12, 12))
    y = 0
    for tile in tiles:
        sheet.paste(tile, (0, y))
        y += tile.height + 6
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest)
    return dest


def frame_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"))
