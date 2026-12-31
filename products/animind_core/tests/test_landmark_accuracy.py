"""Hand-checked landmarks: each point stays within 3% of the annotated face width."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from PIL import Image

from products.animind_core.landmarks import detect

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "landmarks"
GROUND_TRUTH = FIXTURES / "landmark_ground_truth.json"
LIMIT_PCT = 3.0

POINTS = (
    "left_eye",
    "right_eye",
    "left_brow",
    "right_brow",
    "nose",
    "mouth",
    "chin",
)


def _predicted(marks) -> dict[str, tuple[float, float] | None]:
    return {
        "left_eye": marks.left_eye.center.as_xy() if marks.left_eye.visible else None,
        "right_eye": marks.right_eye.center.as_xy() if marks.right_eye.visible else None,
        "left_brow": marks.left_brow.center.as_xy() if marks.left_brow.visible else None,
        "right_brow": marks.right_brow.center.as_xy() if marks.right_brow.visible else None,
        "nose": marks.nose_tip.as_xy(),
        "mouth": marks.mouth_center.as_xy(),
        "chin": marks.chin.as_xy(),
    }


@pytest.mark.timeout(300)
def test_landmark_error_stays_under_three_percent_of_face_width():
    truth = json.loads(GROUND_TRUTH.read_text())
    failures = []
    checked = 0
    for name, record in truth.items():
        image = Image.open(FIXTURES / record["file"]).convert("RGBA")
        marks = detect(image, record["view"])
        if record["view"] != "profile" and marks.backend == "line_color_fallback":
            failures.append(f"{name}: Face Landmarker did not run, backend={marks.backend}")
        predicted = _predicted(marks)
        face_width = float(record["face_width"])
        for key in POINTS:
            if key not in record:
                continue
            checked += 1
            pred = predicted[key]
            gt = record[key]
            if pred is None:
                failures.append(f"{name} {key}: missing, gt={gt}")
                continue
            error = 100.0 * math.hypot(pred[0] - gt[0], pred[1] - gt[1]) / face_width
            if error >= LIMIT_PCT:
                failures.append(
                    f"{name} {key}: {error:.2f}% pred=({pred[0]:.1f},{pred[1]:.1f}) gt={gt} backend={marks.backend}"
                )
    assert checked >= 80
    assert not failures, "landmark error at or above 3% of face width:\n" + "\n".join(failures)
