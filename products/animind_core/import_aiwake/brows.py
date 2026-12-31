"""Draw a resting brow from the Aiwake facial rig when the source has no PNG.

DeepSeek stores brow placement in ``facial_rig.eyebrows`` and the ink in
``puppet.json``. The stroke follows the same taper, bevel, and ink shapes the
show renderer uses. A file already on disk is left alone.
"""
from __future__ import annotations

from typing import Any

from PIL import Image, ImageDraw

INK = (16, 18, 22, 255)
BRASS = (245, 222, 152, 255)


def procedural_brow(
    node: dict[str, Any] | None,
    brows: dict[str, Any],
    manifest: dict[str, Any],
    side: str,
) -> Image.Image | None:
    """Return the neutral brow for ``side``, or None when the rig has no width."""
    if not isinstance(node, dict) or not node.get("width"):
        return None
    width = _placed_width(node)
    style = str(brows.get("style") or "")
    shape = str(node.get("shape") or "")
    stroke = float(node.get("stroke_scale") or 1.0)
    ink = _ink(manifest)
    if shape == "taper":
        image = _tapered_arch(width, bow=0.34, stroke_scale=stroke, ink=ink)
    elif shape == "bevel":
        image = _bevel(width, ink=ink)
    elif style in {"ink", "brass"}:
        image = _contrast(style, width, ink=ink)
    else:
        return None
    if side == "left":
        return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return image


def _placed_width(node: dict[str, Any]) -> int:
    width = float(node.get("width") or 0.0)
    scale_x = float(node.get("scale_x") or 1.0)
    width_scale = float(node.get("width_scale") or 1.0)
    delta = float(node.get("width_delta") or 0.0)
    return max(8, int(round(width * scale_x * width_scale + delta)))


def _ink(manifest: dict[str, Any]) -> tuple[int, int, int, int]:
    brows = manifest.get("brows") if isinstance(manifest.get("brows"), dict) else {}
    palette = manifest.get("palette") if isinstance(manifest.get("palette"), dict) else {}
    raw = str(brows.get("ink_color") or palette.get("ink_outline") or "")
    return _hex(raw) or INK


def _hex(value: str) -> tuple[int, int, int, int] | None:
    text = value.strip().lstrip("#")
    if len(text) != 6:
        return None
    try:
        red = int(text[0:2], 16)
        green = int(text[2:4], 16)
        blue = int(text[4:6], 16)
    except ValueError:
        return None
    return red, green, blue, 255


def _tapered_arch(
    width: int,
    *,
    bow: float,
    stroke_scale: float,
    ink: tuple[int, int, int, int],
) -> Image.Image:
    height = max(20, int(round(width * 0.22)))
    scale = 4
    canvas = Image.new("RGBA", (width * scale, (height + 14) * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    base = max(4.0, width * 0.075 * 0.75) * scale * stroke_scale
    samples = 32
    centerline: list[tuple[float, float]] = []
    for index in range(samples + 1):
        progress = index / samples
        x_pos = (3 + (width - 6) * progress) * scale
        rise = 4 * progress * (1.0 - progress)
        y_pos = (height * 0.78 - height * bow * rise) * scale
        centerline.append((x_pos, y_pos))
    upper: list[tuple[float, float]] = []
    lower: list[tuple[float, float]] = []
    for index, (x_pos, y_pos) in enumerate(centerline):
        progress = index / samples
        thick = base * (1.0 - 0.78 * (progress ** 1.15))
        if index == 0:
            dx, dy = centerline[1][0] - x_pos, centerline[1][1] - y_pos
        elif index == samples:
            dx = x_pos - centerline[index - 1][0]
            dy = y_pos - centerline[index - 1][1]
        else:
            dx = centerline[index + 1][0] - centerline[index - 1][0]
            dy = centerline[index + 1][1] - centerline[index - 1][1]
        length = max(1.0, (dx * dx + dy * dy) ** 0.5)
        nx, ny = -dy / length, dx / length
        upper.append((x_pos + nx * thick / 2, y_pos + ny * thick / 2))
        lower.append((x_pos - nx * thick / 2, y_pos - ny * thick / 2))
    draw.polygon([*upper, *reversed(lower)], fill=ink)
    return canvas.resize((width, height + 14), Image.Resampling.LANCZOS)


def _bevel(width: int, *, ink: tuple[int, int, int, int]) -> Image.Image:
    height = max(16, int(round(width * 0.14)))
    scale = 4
    canvas = Image.new("RGBA", (width * scale, (height + 8) * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    stroke = max(5, int(round(width * 0.075)))
    y_pos = int((height * 0.55) * scale)
    draw.line((4 * scale, y_pos, (width - 4) * scale, y_pos), fill=ink, width=stroke * scale)
    cap = stroke * scale // 2
    for x_pos in (4 * scale, (width - 4) * scale):
        draw.ellipse((x_pos - cap, y_pos - cap, x_pos + cap, y_pos + cap), fill=ink)
    return canvas.resize((width, height + 8), Image.Resampling.LANCZOS)


def _contrast(style: str, width: int, *, ink: tuple[int, int, int, int]) -> Image.Image:
    height = max(18, int(round(width * 0.18)))
    scale = 4
    canvas = Image.new("RGBA", (width * scale, (height + 10) * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    bounds = (2 * scale, 1 * scale, (width - 2) * scale, (height + 12) * scale)
    if style == "ink":
        stroke = max(5, int(round(width * 0.08)))
        draw.arc(bounds, 200, 340, fill=ink, width=stroke * scale)
    else:
        body = max(5, int(round(width * 0.06)))
        draw.arc(bounds, 200, 340, fill=ink, width=(body + 4) * scale)
        draw.arc(bounds, 200, 340, fill=BRASS, width=body * scale)
    return canvas.resize((width, height + 10), Image.Resampling.LANCZOS)
