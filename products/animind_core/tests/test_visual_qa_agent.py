"""Visual QA blocks below 8 and fails closed without a vision model."""
from __future__ import annotations

import json

import numpy as np
from PIL import Image

from products.animind_core.visual_qa_agent.crops import region_boxes, sample_indices, zoom_crop
from products.animind_core.visual_qa_agent.gates import seam_score, tone_blocks
from products.animind_core.visual_qa_agent.judge import ITEMS, judge_sheet, parse_scores
from products.animind_core.visual_qa_agent.observe import observe_video


def test_zoom_doubles_the_crop():
    image = Image.new("RGB", (40, 20), (200, 160, 140))
    zoomed = zoom_crop(image, (4, 2, 12, 10), 4)
    assert zoomed.size == (32, 32)


def test_sample_indices_include_a_view_change():
    trace = {
        "fps": 24,
        "speech": [{"start": 0.5}],
        "frames": [
            {"mouths": [{"view": "front"}]},
            {"mouths": [{"view": "front"}]},
            {"mouths": [{"view": "left"}]},
            {"mouths": [{"view": "left"}]},
        ],
    }
    assert 2 in sample_indices(trace, 4)


def test_region_boxes_use_the_mouth_trace():
    boxes = region_boxes({"mouths": [{"box": [10, 10, 30, 24]}], "faces": [{"browBox": [8, 2, 32, 10]}]}, (80, 60))
    assert boxes["mouth"][0] <= 10 and boxes["mouth"][2] >= 30


def test_score_below_eight_blocks_and_never_approves():
    scores = {item: 9 for item in ITEMS}
    scores["eyebrows"] = 7
    parsed = parse_scores({"scores": scores, "notes": "brow gap"})
    assert parsed["block"] is True
    assert parsed["approve"] is False


def test_missing_vision_fails_closed(monkeypatch, tmp_path):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("GROK_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    sheet = tmp_path / "sheet.png"
    Image.new("RGB", (16, 16), (10, 10, 10)).save(sheet)
    result = judge_sheet(sheet)
    assert result["block"] is True
    assert result["approve"] is False
    assert result["provider"] is None


def test_flat_rectangle_is_a_tone_block():
    rgb = np.full((64, 64, 3), 180, np.uint8)
    rgb[16:40, 16:40] = 40
    assert tone_blocks(rgb)["hits"] >= 1


def test_straight_seam_fails():
    rgb = np.full((80, 80, 3), (210, 170, 150), np.uint8)
    rgb[40:, :] = (120, 80, 70)
    face = {"eyeX": 40, "eyeY": 28, "chin": 62, "height": 50}
    result = seam_score(rgb, face, [34, 44, 46, 52])
    assert result["pass"] is False


def test_observe_without_judge_still_blocks(tmp_path, monkeypatch):
    mp4 = tmp_path / "clip.mp4"
    # A one-frame mp4 is unnecessary: observe extracts frames, so stub extraction.
    image = Image.new("RGB", (64, 48), (200, 160, 140))

    def fake_extract(_mp4, _index):
        return image

    monkeypatch.setattr("products.animind_core.visual_qa_agent.observe.extract_frame", fake_extract)
    monkeypatch.setattr("products.animind_core.visual_qa_agent.crops.extract_frame", fake_extract)
    monkeypatch.setattr("products.animind_core.visual_qa_agent.observe.frame_count", lambda _mp4: 1)
    monkeypatch.setattr("products.animind_core.visual_qa_agent.crops.frame_count", lambda _mp4: 1)
    trace = tmp_path / "frames.json"
    trace.write_text(json.dumps({
        "fps": 24, "size": [64, 48], "speech": [],
        "frames": [{"mouths": [{"box": [20, 20, 36, 30], "view": "front", "layers": 1}], "faces": []}],
    }), encoding="utf-8")
    report = observe_video(mp4, tmp_path / "out", trace_path=trace, reference=tmp_path / "missing.png", judge=False)
    assert report["mode"] == "observe"
    assert report["approve"] is False
    assert report["block"] is True
    assert (tmp_path / "out" / "report.json").is_file()
