"""Observe mode: measure and score. Never marks a render approved."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from .crops import (
    contact_sheet,
    extract_frame,
    frame_count,
    load_trace,
    sample_indices,
    write_crops,
)
from .gates import frame_gates, inspect_frame, optional_matrix_gates, pack_gates
from .judge import judge_sheet

DEFAULT_REF = Path("/workspace/animindly/assets/validated-puppets/albert_einstein/views/front/head.png")


def observe_video(
    mp4: Path,
    out_dir: Path,
    *,
    trace_path: Path | None = None,
    reference: Path | None = None,
    skin: Path | None = None,
    judge: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    trace = load_trace(trace_path)
    ref = reference or DEFAULT_REF
    crops = write_crops(mp4, out_dir / "crops", trace, ref if ref.is_file() else None)
    sheet = contact_sheet(crops, out_dir / "sheet.png")
    ref_img = Image.open(ref).convert("RGB") if ref.is_file() else None
    sampled = []
    count = frame_count(mp4)
    if trace and trace.get("frames"):
        count = min(count, len(trace["frames"]))
    for index in sample_indices(trace, count):
        frame = extract_frame(mp4, index)
        frame_trace = trace["frames"][index] if trace and index < len(trace["frames"]) else None
        sampled.append({"frame": index, **inspect_frame(frame, frame_trace, ref_img)})
    vision = judge_sheet(sheet) if judge else {
        "provider": None, "block": True, "approve": False, "notes": "judge skipped", "scores": {},
    }
    deterministic_fail = any(not row["pass"] for row in sampled)
    report = {
        "mode": "observe",
        "mp4": str(mp4),
        "approve": False,
        "block": bool(vision.get("block") or deterministic_fail),
        "matrix": optional_matrix_gates(),
        "pack": pack_gates(skin),
        "frames": frame_gates(mp4, trace),
        "samples": sampled,
        "vision": vision,
        "sheet": str(sheet),
        "crops": len(crops),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
