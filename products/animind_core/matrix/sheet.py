"""Contact sheet of ``animind.matrix.v1``. A missing or failed cell is drawn in red."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from . import contract
from .compose import BACKDROP, Compositor, face_box
from .gates import Check
from .pack import Pack

CELL = 92
LABEL = 118
RED = (196, 42, 42, 255)
INK = (28, 28, 32, 255)
PAPER = (244, 241, 234, 255)


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _pose(column: dict[str, str]) -> dict:
    group, label = column["group"], column["label"]
    if group == "mouth":
        return {"mouth": label, "lid": "open", "expression": "neutral", "gaze": (0.0, 0.0)}
    if group == "eyes":
        if label == "half":
            return {"mouth": "X", "lid": "half", "expression": "neutral", "gaze": (0.0, 0.0)}
        if label == "closed":
            return {"mouth": "X", "lid": "closed", "expression": "neutral", "gaze": (0.0, 0.0)}
        gaze = {"gaze_left": (-1.0, 0.0), "gaze_right": (1.0, 0.0)}.get(label, (0.0, 0.0))
        return {"mouth": "X", "lid": "open", "expression": "neutral", "gaze": gaze}
    if group == "brows":
        expression = {"raised_max": "surprised", "frown": "angry"}.get(label, "neutral")
        return {"mouth": "X", "lid": "open", "expression": expression, "gaze": (0.0, 0.0)}
    return {"mouth": "rest", "lid": None, "expression": label, "gaze": None}


def _failed(checks: list[Check], view: str, column: dict[str, str]) -> bool:
    marks = {mark for check in checks if not check.passed and check.view in {view, "front", "pack"} for mark in check.marks}
    group, label = column["group"], column["label"]
    if group == "mouth" and (f"mouth:{label}" in marks or any(check.gate.startswith("mouth") and not check.passed and check.view == view for check in checks)):
        return f"mouth:{label}" in marks or label in {"X", "D"}
    if group == "eyes" and any(mark.startswith("lid:") or mark.startswith("eyes:") for mark in marks):
        return True
    if group == "brows" and any(check.gate == "brows" and not check.passed and check.view == view for check in checks):
        return True
    if group == "expression" and f"expression:{label}" in marks:
        return True
    if group in {"mouth", "expression"} and any(
        check.gate == "side_mouths" and not check.passed and view in check.note for check in checks
    ):
        return True
    return any(not check.passed and check.view == view and check.gate in {"completeness", "true_front", "scale", "skin", "cutout", "body"} for check in checks)


def build(pack: Pack, checks: list[Check], path: Path) -> Path:
    """One row per matrix view, one column per contract column."""
    columns = contract.columns()
    rows = [
        name for name in contract.VIEWS
        if name in pack.views or (name in contract.REQUIRED_VIEWS and not (name == "profile" and pack.profile_optional))
    ]
    width = LABEL + len(columns) * CELL
    height = 36 + LABEL + len(rows) * CELL
    sheet = Image.new("RGBA", (width, height), PAPER)
    draw = ImageDraw.Draw(sheet)
    font, small = _font(14), _font(10)
    draw.text((8, 8), f"{pack.name}  {contract.SCHEMA}", fill=INK, font=font)
    for index, column in enumerate(columns):
        draw.text((LABEL + index * CELL + 4, 40), column["label"][:10], fill=INK, font=small)
    for row, name in enumerate(rows):
        y = 36 + LABEL + row * CELL
        draw.text((8, y + 36), contract.web_view(name), fill=INK, font=small)
        view = pack.views.get(name)
        for index, column in enumerate(columns):
            x = LABEL + index * CELL
            box = (x + 2, y + 2, x + CELL - 2, y + CELL - 2)
            missing = view is None or view.face is None
            if not missing and column["group"] == "mouth" and view.mouth(column["label"]) is None:
                missing = True
            if not missing and column["group"] == "expression" and view.mouth(contract.expression(column["label"]).mouth) is None:
                missing = True
            if missing:
                draw.rectangle(box, fill=RED)
                draw.text((x + 8, y + 36), "Missing", fill=(255, 255, 255, 255), font=small)
                continue
            pose = _pose(column)
            cell = Compositor(view, face_box(view), BACKDROP).cell(
                pose["mouth"], lid=pose["lid"], expression=pose["expression"], gaze=pose["gaze"],
            )
            cell = cell.resize((CELL - 6, CELL - 6), Image.Resampling.LANCZOS)
            sheet.paste(cell, (x + 3, y + 3))
            if _failed(checks, name, column):
                draw.rectangle(box, outline=RED, width=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.convert("RGB").save(path, format="PNG", optimize=True)
    return path


def mouth_zooms(pack: Pack, folder: Path) -> Path:
    """2x crops of the seated mouth on every view, plus the mouth sprites of that view."""
    from .compose import Compositor, face_box  # noqa: PLC0415

    folder.mkdir(parents=True, exist_ok=True)
    views = [name for name in contract.VIEWS if name in pack.views]
    codes = [code for code in contract.MOUTHS]
    tile = 220
    width = 160 + tile + 24 + max(1, len(codes)) * 72
    height = 28 + max(1, len(views)) * (tile + 80)
    sheet = Image.new("RGBA", (width, height), PAPER)
    draw = ImageDraw.Draw(sheet)
    font = _font(14)
    draw.text((8, 6), f"{pack.name} mouths 2x", fill=INK, font=font)
    for row, name in enumerate(views):
        view = pack.views[name]
        y = 28 + row * (tile + 80)
        draw.text((8, y + 8), contract.web_view(name), fill=INK, font=font)
        face = view.face
        if face is None or face.mouth is None:
            draw.text((140, y + 40), "missing", fill=RED, font=font)
            continue
        origin = face_box(view)
        cell = Compositor(view, origin, BACKDROP).cell("X", lid="open", expression="neutral")
        unit = face.height
        mx, my = face.mouth[0] - origin[0], face.mouth[1] - origin[1]
        half = 0.42 * unit
        box = (
            max(0, int(mx - half)), max(0, int(my - 0.28 * unit)),
            min(cell.width, int(mx + half)), min(cell.height, int(my + 0.36 * unit)),
        )
        if box[2] <= box[0] or box[3] <= box[1]:
            draw.text((140, y + 40), "missing", fill=RED, font=font)
            continue
        crop = cell.crop(box)
        zoom = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.NEAREST)
        zoom.save(folder / f"zoom_{name}_2x.png")
        preview = zoom.copy()
        preview.thumbnail((tile, tile), Image.Resampling.NEAREST)
        sheet.paste(preview, (140, y))
        for index, code in enumerate(codes):
            sprite = view.mouth(code)
            slot = (140 + tile + 12 + index * 72, y)
            if sprite is None or not sprite.drawn:
                draw.rectangle((slot[0], slot[1], slot[0] + 64, slot[1] + 64), fill=RED)
                continue
            drawn = sprite.image.getchannel("A").point(lambda value: 255 if value >= 128 else 0).getbbox()
            if drawn is None:
                draw.rectangle((slot[0], slot[1], slot[0] + 64, slot[1] + 64), fill=RED)
                continue
            ink = sprite.image.crop(drawn)
            grown = ink.resize((max(1, ink.width * 2), max(1, ink.height * 2)), Image.Resampling.NEAREST)
            grown.thumbnail((64, 64), Image.Resampling.NEAREST)
            sheet.paste(grown, slot, grown)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "zoom_mouths_2x.png"
    sheet.convert("RGB").save(path, format="PNG", optimize=True)
    return path


def feature_zooms(pack: Pack, folder: Path) -> None:
    """2x crops of the mouth, the eyes and the brows on every view."""
    folder.mkdir(parents=True, exist_ok=True)
    eyes = (
        ("open", {"lid": "open", "gaze": (0.0, 0.0)}),
        ("half", {"lid": "half", "gaze": (0.0, 0.0)}),
        ("closed", {"lid": "closed", "gaze": (0.0, 0.0)}),
        ("gaze_left", {"lid": "open", "gaze": (-1.0, 0.0)}),
        ("gaze_right", {"lid": "open", "gaze": (1.0, 0.0)}),
        ("gaze_up", {"lid": "open", "gaze": (0.0, -1.0)}),
        ("gaze_down", {"lid": "open", "gaze": (0.0, 1.0)}),
    )
    brows = (("neutral", "neutral"), ("raised", "surprised"), ("furrowed", "angry"))
    for name, view in pack.views.items():
        face = view.face
        if face is None or not face.eyes:
            continue
        painter = Compositor(view, backdrop=BACKDROP)
        _save_zoom(painter.cell("X", lid="open", expression="neutral"), face.eyes, folder / f"zoom_eye_{name}_2x.png")
        for label, pose in eyes:
            cell = painter.cell("X", lid=pose["lid"], expression="neutral", gaze=pose["gaze"])
            _save_zoom(cell, face.eyes, folder / f"zoom_eye_{label}_{name}_2x.png")
        boxes = _brow_boxes(view)
        if boxes:
            for label, expression in brows:
                cell = painter.cell("X", lid="open", expression=expression)
                _save_zoom(cell, boxes, folder / f"zoom_brow_{label}_{name}_2x.png")
            _save_zoom(
                painter.cell("X", lid="open", expression="neutral"), boxes, folder / f"zoom_brow_{name}_2x.png",
            )


def _save_zoom(cell: Image.Image, boxes: list, path: Path) -> None:
    x0 = min(box[0] for box in boxes)
    y0 = min(box[1] for box in boxes)
    x1 = max(box[2] for box in boxes)
    y1 = max(box[3] for box in boxes)
    pad = 12
    crop = cell.crop((max(0, x0 - pad), max(0, y0 - pad), min(cell.width, x1 + pad), min(cell.height, y1 + pad)))
    crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.NEAREST).save(path)


def _brow_boxes(view) -> list[tuple[int, int, int, int]]:
    boxes = []
    for side in ("left", "right"):
        layer = view.layer(f"brow_{side}")
        if layer and layer.box:
            boxes.append(layer.box)
    return boxes
