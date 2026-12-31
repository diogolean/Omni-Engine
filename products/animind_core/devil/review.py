"""Review sheets: matrix, 2x zooms, and the gate report."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from products.animind_core.matrix import contract, gates, settle
from products.animind_core.matrix.compose import BACKDROP, Compositor, face_box
from products.animind_core.matrix.pack import Pack, load

from .gates import run_extra

PAPER = (244, 241, 234, 255)
INK = (28, 28, 32, 255)


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _zoom_row(pack: Pack, folder: Path, kind: str, poses: list[tuple[str, dict]]) -> Path:
    tile = 220
    views = [name for name in ("front", "left", "right") if name in pack.views]
    sheet = Image.new("RGBA", (140 + len(poses) * (tile + 8), 36 + len(views) * (tile + 28)), PAPER)
    draw = ImageDraw.Draw(sheet)
    font = _font(14)
    draw.text((8, 8), f"{pack.name} {kind} 2x", fill=INK, font=font)
    for row, name in enumerate(views):
        view = pack.views[name]
        y = 36 + row * (tile + 28)
        draw.text((8, y + 90), contract.web_view(name), fill=INK, font=font)
        origin = face_box(view)
        for index, (label, pose) in enumerate(poses):
            cell = Compositor(view, origin, BACKDROP).cell(
                pose.get("mouth", "X"), lid=pose.get("lid"), expression=pose.get("expression", "neutral"),
                gaze=pose.get("gaze"),
            )
            face = view.face
            if face is None:
                continue
            if kind == "eyes":
                box = (
                    max(0, int(face.eyes[0][0] - origin[0] - 12)),
                    max(0, int(min(b[1] for b in face.eyes) - origin[1] - 10)),
                    min(cell.width, int(face.eyes[-1][2] - origin[0] + 12)),
                    min(cell.height, int(max(b[3] for b in face.eyes) - origin[1] + 10)),
                )
            elif kind == "brows":
                box = (
                    max(0, int(face.eyes[0][0] - origin[0] - 16)),
                    max(0, int(min(b[1] for b in face.eyes) - origin[1] - 0.28 * face.height)),
                    min(cell.width, int(face.eyes[-1][2] - origin[0] + 16)),
                    min(cell.height, int(max(b[3] for b in face.eyes) - origin[1] + 8)),
                )
            else:
                mx, my = face.mouth[0] - origin[0], face.mouth[1] - origin[1]
                half = 0.42 * face.height
                box = (
                    max(0, int(mx - half)), max(0, int(my - 0.28 * face.height)),
                    min(cell.width, int(mx + half)), min(cell.height, int(my + 0.36 * face.height)),
                )
            crop = cell.crop(box)
            zoom = crop.resize((max(1, crop.width * 2), max(1, crop.height * 2)), Image.Resampling.NEAREST)
            zoom.save(folder / f"zoom_{kind}_{name}_{label}_2x.png")
            preview = zoom.copy()
            preview.thumbnail((tile, tile), Image.Resampling.NEAREST)
            sheet.paste(preview, (140 + index * (tile + 8), y))
            draw.text((140 + index * (tile + 8), y + tile - 2), label[:16], fill=INK, font=_font(11))
    path = folder / f"zoom_{kind}_2x.png"
    sheet.convert("RGB").save(path, format="PNG", optimize=True)
    return path


def write_review(folder: Path, out: Path) -> dict:
    folder, out = Path(folder), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    record = settle.settle(folder, out, do_repair=False)
    pack = load(folder)
    extra = run_extra(pack)
    shared = gates.run(pack)
    wanted = {
        "mouth_anchor", "mouth_inside", "mouth_halo", "jaw_edge", "mouth_lip", "views_complete",
    }
    report = {
        "schema": contract.SCHEMA,
        "name": pack.name,
        "ready": bool(record.get("ready")) and all(check.passed for check in extra),
        "sharedReady": bool(record.get("ready")),
        "failedGates": sorted({check.gate for check in [*shared, *extra] if not check.passed}),
        "required": sorted(wanted | set(EXTRA_GATES_SAFE())),
        "checks": [check.to_dict() for check in shared] + [check.to_dict() for check in extra],
    }
    (out / "gates_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        f"# Devil matrix gates",
        f"ready: {report['ready']}",
        f"shared matrix ready: {report['sharedReady']}",
        f"failed: {', '.join(report['failedGates']) or 'none'}",
        "",
    ]
    for check in report["checks"]:
        mark = "PASS" if check["passed"] else "FAIL"
        lines.append(f"- {mark} {check['gate']} [{check['view']}] {check.get('note') or ''}".rstrip())
    (out / "gates_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _zoom_row(pack, out, "mouths", [
        *[(code, {"mouth": code, "lid": "open", "expression": "neutral", "gaze": (0.0, 0.0)}) for code in (*contract.VISEMES, "smile")],
        *[(name, {"mouth": "rest", "lid": "open", "expression": name, "gaze": (0.0, 0.0)}) for name in contract.EXPRESSION_ORDER],
    ])
    _zoom_row(pack, out, "eyes", [
        ("open", {"mouth": "X", "lid": "open", "gaze": (0.0, 0.0)}),
        ("half", {"mouth": "X", "lid": "half", "gaze": (0.0, 0.0)}),
        ("closed", {"mouth": "X", "lid": "closed", "gaze": (0.0, 0.0)}),
        ("gaze_left", {"mouth": "X", "lid": "open", "gaze": (-1.0, 0.0)}),
        ("gaze_right", {"mouth": "X", "lid": "open", "gaze": (1.0, 0.0)}),
        ("gaze_up", {"mouth": "X", "lid": "open", "gaze": (0.0, -1.0)}),
        ("gaze_down", {"mouth": "X", "lid": "open", "gaze": (0.0, 1.0)}),
    ])
    _zoom_row(pack, out, "brows", [
        ("neutral", {"mouth": "X", "lid": "open", "expression": "neutral"}),
        ("raised", {"mouth": "X", "lid": "open", "expression": "surprised"}),
        ("frown", {"mouth": "X", "lid": "open", "expression": "angry"}),
    ])
    return report


def EXTRA_GATES_SAFE() -> tuple[str, ...]:
    from .gates import EXTRA_GATES
    return EXTRA_GATES
