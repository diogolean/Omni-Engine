"""Flat cel painting for parts a puppet lacks: skin fills, lids, irises, brows. No image model."""
from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .pack import INK, Sprite

INK_COLOUR = (38, 28, 28)
_SUPERSAMPLE = 4


def lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def rgb(values: np.ndarray) -> np.ndarray:
    return np.clip(cv2.cvtColor(values.astype(np.float32), cv2.COLOR_LAB2RGB) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def crop(array: np.ndarray, pad: int = 1) -> Sprite:
    """The drawn part of a canvas-sized RGBA array."""
    ys, xs = np.nonzero(array[..., 3])
    if not ys.size:
        return Sprite(Image.new("RGBA", (2, 2)), 0, 0)
    y0, y1 = max(0, ys.min() - pad), min(array.shape[0], ys.max() + 1 + pad)
    x0, x1 = max(0, xs.min() - pad), min(array.shape[1], xs.max() + 1 + pad)
    return Sprite(Image.fromarray(array[y0:y1, x0:x1].copy(), "RGBA"), int(x0), int(y0))


def _spread(values: np.ndarray, weight: np.ndarray, reach: float) -> np.ndarray:
    """Weighted average of the known pixels, nearest ones first."""
    out = np.zeros(values.shape, np.float32)
    left = np.ones(weight.shape, np.float32)
    sigma = 1.5
    while sigma < 4 * reach + 3:
        den = cv2.GaussianBlur(weight, (0, 0), sigma)
        num = cv2.GaussianBlur(values * (weight if values.ndim == 2 else weight[..., None]), (0, 0), sigma)
        share = np.clip(den / 0.15, 0, 1) * left
        ratio = num / np.maximum(den if values.ndim == 2 else den[..., None], 1e-6)
        out += ratio * (share if values.ndim == 2 else share[..., None])
        left -= share
        sigma *= 1.8
    return out / np.maximum(1 - left if values.ndim == 2 else (1 - left)[..., None], 1e-6)


def cel_fill(image: np.ndarray, hole: np.ndarray, *, avoid: np.ndarray | None = None) -> np.ndarray:
    """Fill ``hole`` with the flat tones around it and keep the hard edge between light and shade.

    An ordinary inpaint averages the two tones into a blur. Here each tone is carried into the
    hole on its own and every pixel takes one of them.
    """
    out = image.copy()
    ys, xs = np.nonzero(hole)
    if not ys.size:
        return out
    reach = max(6, int(0.5 * min(np.ptp(ys) + 1, np.ptp(xs) + 1)))
    pad = reach + 12
    y0, y1 = max(0, ys.min() - pad), min(image.shape[0], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(image.shape[1], xs.max() + pad)
    part, gap = image[y0:y1, x0:x1], hole[y0:y1, x0:x1]
    known = (part[..., 3] >= 250) & ~gap
    if avoid is not None:
        known &= ~avoid[y0:y1, x0:x1]
    ring = known & cv2.dilate(gap.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)).astype(bool)
    colours = lab(part[..., :3])
    if ring.sum() < 12:
        return out
    middle = float(np.median(colours[..., 0][ring]))
    paint = ring & (colours[..., 0] > 0.62 * middle)  # outlines and lashes are not a tone
    sample = colours[paint]
    if len(sample) < 12:
        return out
    count = min(3, len(sample) // 4)
    _err, _labels, tones = cv2.kmeans(sample, count, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.2), 3, cv2.KMEANS_PP_CENTERS)
    kept: list[np.ndarray] = []
    for tone in tones:
        if all(np.linalg.norm(tone - other) > 5 for other in kept):
            kept.append(tone)
    near = np.stack([np.linalg.norm(colours - tone, axis=2) for tone in kept])
    label = near.argmin(axis=0)
    usable = paint & (near.min(axis=0) < 9)
    votes = np.stack([_spread(((label == i) & usable).astype(np.float32), usable.astype(np.float32), reach) for i in range(len(kept))])
    winner = votes.argmax(axis=0)
    fill = np.zeros(colours.shape, np.float32)
    for i in range(len(kept)):
        mine = (label == i) & usable
        if mine.any():
            fill[winner == i] = _spread(colours, mine.astype(np.float32), reach)[winner == i]
    soft = cv2.GaussianBlur(gap.astype(np.float32), (0, 0), 0.7)
    soft = np.maximum(soft, gap.astype(np.float32))[..., None] * (part[..., 3:4] > 0)
    mixed = part[..., :3] * (1 - soft) + rgb(fill) * soft
    out[y0:y1, x0:x1, :3] = np.clip(mixed + 0.5, 0, 255).astype(np.uint8)
    return out


def stroke(size: tuple[int, int], points: Sequence[tuple[float, float]], widths: Sequence[float], colour: Sequence[int]) -> np.ndarray:
    """A tapered, anti-aliased ink line on a canvas."""
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    pad = max(widths) + 3
    x0, y0 = int(min(xs) - pad), int(min(ys) - pad)
    w, h = int(max(xs) + pad) - x0 + 1, int(max(ys) + pad) - y0 + 1
    s = _SUPERSAMPLE
    image = Image.new("RGBA", (w * s, h * s), (*colour[:3], 0))
    draw = ImageDraw.Draw(image)
    steps = 60
    t = np.linspace(0, 1, len(points))
    fine = np.linspace(0, 1, steps)
    fx, fy, fw = (np.interp(fine, t, v) for v in (xs, ys, widths))
    for x, y, width in zip(fx, fy, fw):
        r = max(0.35, width / 2) * s
        cx, cy = (x - x0) * s, (y - y0) * s
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*colour[:3], 255))
    small = image.resize((w, h), Image.Resampling.LANCZOS)
    flat = np.asarray(small).copy()
    flat[..., :3] = colour[:3]
    return Sprite(Image.fromarray(flat, "RGBA"), x0, y0).on(size).copy()


def over(base: np.ndarray, top: np.ndarray) -> np.ndarray:
    merged = Image.fromarray(base, "RGBA")
    merged.alpha_composite(Image.fromarray(top, "RGBA"))
    return np.asarray(merged).copy()


def curve(points: Sequence[tuple[float, float]], count: int = 24) -> list[tuple[float, float]]:
    """A quadratic through the first, middle and last point."""
    (x0, y0), (xm, ym), (x1, y1) = points
    cx, cy = 2 * xm - (x0 + x1) / 2, 2 * ym - (y0 + y1) / 2
    return [((1 - t) ** 2 * x0 + 2 * t * (1 - t) * cx + t * t * x1, (1 - t) ** 2 * y0 + 2 * t * (1 - t) * cy + t * t * y1)
            for t in np.linspace(0, 1, count)]


def lids(size: tuple[int, int], opening: np.ndarray, boxes: Sequence[tuple[int, int, int, int]], skin: Sequence[int], ink: Sequence[int], unit: float,
         amount: float) -> np.ndarray:
    """A skin lid lowered over each opening by ``amount`` with a lash line on its edge."""
    canvas = np.zeros((size[1], size[0], 4), np.uint8)
    grow = max(2, int(round(0.012 * unit)))
    grown = cv2.dilate(opening.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2)).astype(bool)
    lines = []
    for x0, y0, x1, y1 in boxes:
        columns = np.arange(max(0, x0 - grow), min(size[0], x1 + grow))
        window = grown[:, columns]
        filled = window.any(axis=0)
        columns = columns[filled]
        near = (slice(max(0, y0 - 3 * grow), y1 + 3 * grow), columns)
        block = grown[near]
        top = near[0].start + block.argmax(axis=0)
        bottom = near[0].start + block.shape[0] - 1 - block[::-1].argmax(axis=0)
        edge = top + (bottom - top) * amount
        # The lash is one smooth curve, not the pixel outline of the socket.
        share = (columns - columns[0]) / max(1, columns[-1] - columns[0])
        smooth = np.polyval(np.polyfit(share, edge, 3), share)
        for column, high, low in zip(columns, top, np.clip(smooth, top, bottom + 1)):
            canvas[high:int(round(low)) + 1, column] = (*skin[:3], 255)
        picks = np.linspace(0, len(columns) - 1, 9).astype(int)
        lines.append([(float(columns[i]), float(smooth[i])) for i in picks])
    alpha = cv2.GaussianBlur(canvas[..., 3], (0, 0), 0.6)
    canvas[..., :3] = skin[:3]
    canvas[..., 3] = np.maximum(alpha, canvas[..., 3])
    wide = max(1.6, 0.016 * unit)
    for line in lines:
        widths = [wide * (0.45 + 0.55 * np.sin(np.pi * i / (len(line) - 1))) for i in range(len(line))]
        canvas = over(canvas, stroke(size, line, widths, ink))
    return canvas


def iris(size: tuple[int, int], centre: tuple[float, float], radius: float, colour: Sequence[int]) -> np.ndarray:
    """Dark ring, iris, pupil and one highlight."""
    s = _SUPERSAMPLE
    side = int(2 * radius + 6)
    image = Image.new("RGBA", (side * s, side * s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    def disc(dx: float, dy: float, r: float, fill: tuple[int, int, int]) -> None:
        cx, cy = (side / 2 + dx) * s, (side / 2 + dy) * s
        draw.ellipse((cx - r * s, cy - r * s, cx + r * s, cy + r * s), fill=(*fill, 255))

    dark = tuple(int(v * 0.45) for v in colour[:3])
    disc(0, 0, radius, dark)
    disc(0, 0, radius * 0.86, tuple(int(v) for v in colour[:3]))
    disc(0, 0, radius * 0.50, (18, 13, 13))
    disc(-radius * 0.32, -radius * 0.34, radius * 0.20, (255, 255, 255))
    small = image.resize((side, side), Image.Resampling.LANCZOS)
    return Sprite(small, int(round(centre[0] - side / 2)), int(round(centre[1] - side / 2))).on(size).copy()


def brow(size: tuple[int, int], box: tuple[int, int, int, int], side: str, unit: float, ink: Sequence[int]) -> np.ndarray:
    """A tapered arc over one eye, thick at the nose."""
    x0, y0, x1, _y1 = box
    width = x1 - x0
    outer, inner = (x0 - 0.12 * width, x1 + 0.02 * width) if side == "left" else (x1 + 0.12 * width, x0 - 0.02 * width)
    base = y0 - 0.075 * unit
    line = curve([(outer, base + 0.02 * unit), ((outer + inner) / 2, base - 0.035 * unit), (inner, base + 0.005 * unit)])
    widths = np.interp(np.linspace(0, 1, len(line)), (0, 0.6, 1), (0.008 * unit, 0.024 * unit, 0.018 * unit))
    return stroke(size, line, widths, ink)


def opaque(array: np.ndarray) -> np.ndarray:
    return array[..., 3] >= INK
