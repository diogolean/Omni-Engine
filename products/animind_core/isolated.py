"""One finished puppet, alone, drawn the way the character page draws it.

``python -m products.animind_core.isolated`` renders the approval sequence:
front, three-quarter left, front, three-quarter right, front. The voice picks
the mouth. The head does not follow the voice. The set is a cartoon library
drawn here, with no image model.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import wave
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import brow_draw, puppet_actor

W, H, FPS = 1920, 1080, 24
# The approval clip is a 1080-line master. Edge travel is judged in these pixels.
EDGE_PX = 8
IOU_MIN = 0.96
# Approval order. Each hold is one spoken stretch; the turn sits in the pause before the next.
SEQUENCE = ("front", "left", "front", "right", "front")
EMOTIONS = ("neutral", "thoughtful", "surprised", "happy", "neutral")
QUOTE = "Everything should be made as simple as possible, but not simpler."


def library(size: tuple[int, int] = (W, H)) -> Image.Image:
    """A warm cartoon study: shelves, books, a chalkboard, a wooden floor."""
    width, height = size
    sx, sy = width / 1280, height / 720
    image = Image.new("RGB", size, (92, 62, 40))
    draw = ImageDraw.Draw(image)
    for y in range(height):
        shade = int(78 + 28 * (y / height))
        draw.line((0, y, width, y), fill=(shade + 18, shade, shade - 16))
    floor = int(height * 0.78)
    draw.rectangle((0, floor, width, height), fill=(122, 82, 46))
    plank = max(2, int(46 * sx))
    for x in range(0, width, plank):
        draw.line((x, floor, x + int(18 * sx), height), fill=(104, 68, 38), width=max(2, int(2 * sy)))
    _shelf(draw, int(18 * sx), int(36 * sy), int(250 * sx), floor - int(8 * sy), sx, sy)
    _shelf(draw, width - int(268 * sx), int(36 * sy), width - int(18 * sx), floor - int(8 * sy), sx, sy)
    board = (int(292 * sx), int(48 * sy), width - int(292 * sx), int(height * 0.46))
    draw.rounded_rectangle(board, max(4, int(8 * sy)), fill=(86, 54, 32))
    inset = max(6, int(12 * sx))
    draw.rounded_rectangle((board[0] + inset, board[1] + inset, board[2] - inset, board[3] - inset), 4, fill=(32, 58, 46))
    chalk = (214, 220, 206)
    draw.arc(
        (board[0] + int(70 * sx), board[1] + int(36 * sy), board[0] + int(150 * sx), board[1] + int(110 * sy)),
        200, 40, fill=chalk, width=max(2, int(2 * sy)),
    )
    draw.line(
        (board[0] + int(180 * sx), board[1] + int(70 * sy), board[0] + int(280 * sx), board[1] + int(70 * sy)),
        fill=chalk, width=max(2, int(2 * sy)),
    )
    draw.line(
        (board[0] + int(180 * sx), board[1] + int(92 * sy), board[0] + int(250 * sx), board[1] + int(92 * sy)),
        fill=chalk, width=max(2, int(2 * sy)),
    )
    draw.rectangle(
        (board[0] + int(16 * sx), board[3] - int(22 * sy), board[2] - int(16 * sx), board[3] - int(14 * sy)),
        fill=(120, 78, 44),
    )
    # A ledge the bust stands behind, so the cut of the torso is not hanging in the air.
    draw.rectangle((0, int(height * 0.86), width, height), fill=(96, 62, 36))
    draw.rectangle((0, int(height * 0.86), width, int(height * 0.875)), fill=(148, 102, 58))
    return image


def _shelf(draw: ImageDraw.ImageDraw, x0: int, y0: int, x1: int, y1: int, sx: float, sy: float) -> None:
    draw.rectangle((x0, y0, x1, y1), fill=(74, 46, 28))
    pad_x, pad_y = max(4, int(8 * sx)), max(4, int(8 * sy))
    draw.rectangle((x0 + pad_x, y0 + pad_y, x1 - pad_x, y1 - pad_y), fill=(58, 36, 24))
    colours = ((146, 62, 48), (62, 86, 112), (168, 132, 64), (84, 104, 72), (120, 72, 96), (176, 156, 112))
    shelf_h = max(24, int(78 * sy))
    y = y0 + max(8, int(16 * sy))
    tone = 0
    while y + shelf_h < y1 - max(6, int(10 * sy)):
        draw.rectangle((x0 + pad_x, y + shelf_h - max(4, int(8 * sy)), x1 - pad_x, y + shelf_h), fill=(96, 62, 36))
        x = x0 + max(8, int(14 * sx))
        while x < x1 - max(12, int(22 * sx)):
            tall = int((46 + (tone * 7) % 18) * sy)
            wide = max(6, int((12 + (tone * 5) % 10) * sx))
            draw.rectangle((x, y + shelf_h - max(4, int(10 * sy)) - tall, x + wide, y + shelf_h - max(4, int(10 * sy))), fill=colours[tone % len(colours)])
            x += wide + max(2, int(3 * sx))
            tone += 1
        y += shelf_h


def place(actor: puppet_actor.Actor, size: tuple[int, int] = (W, H)) -> tuple[float, tuple[float, float]]:
    """Scale and origin that put the eye line in the upper third and the bust on the ledge."""
    scale = 0.56 * size[1] / 720
    eye = actor.eye_y * scale
    origin = ((size[0] - actor.canvas[0] * scale) / 2, size[1] * 0.40 - eye)
    return scale, origin


def script_for(duration_s: float) -> list[dict[str, Any]]:
    """Five holds in ``SEQUENCE``, with a pause long enough to turn."""
    gap = 1.16  # long enough for the closed-eye morph, half before the next line and half after
    hold = (duration_s - gap * (len(SEQUENCE) - 1)) / len(SEQUENCE)
    lines = []
    cursor = 0.0
    for index, (view, emotion) in enumerate(zip(SEQUENCE, EMOTIONS, strict=True)):
        start = cursor
        end = duration_s if index == len(SEQUENCE) - 1 else start + hold
        lines.append({
            "speaker": 0, "text": QUOTE, "startMs": int(start * 1000), "endMs": int(end * 1000),
            "emotion": emotion, "view": view, "visemes": [],
        })
        cursor = end + gap
    return lines


def viseme_at(cues: list[dict[str, Any]], t: float) -> str:
    current = "X"
    for cue in cues:
        if cue["t"] > t:
            break
        current = str(cue["v"])
    return current


def read_cues(audio: Path, text: str) -> list[dict[str, Any]]:
    from animation.parametric import rhubarb

    found = rhubarb.analyze_visemes(audio, dialog_text=text, allow_download=False)
    if not found:
        return [{"t": 0.0, "v": "X"}]
    return [{"t": float(t), "v": str(code)} for t, code in found]


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / float(handle.getframerate())


class Isolated:
    """Frames of one puppet on the library set."""

    def __init__(self, pack: Path, audio: Path, cues: list[dict[str, Any]] | None = None) -> None:
        actor = puppet_actor.load(pack)
        if actor is None or "front" not in actor.views or "left" not in actor.views or "right" not in actor.views:
            raise SystemExit(f"{pack}: need a real front and both three-quarter views")
        self.actor = actor
        self.audio = audio
        self.duration_s = wav_duration(audio)
        self.script = script_for(self.duration_s)
        self.cues = cues if cues is not None else read_cues(audio, QUOTE)
        self.performance = puppet_actor.Performance(actor, self.script, 0)
        self.scale, self.origin = place(actor)
        self.background = library().convert("RGBA")
        self.frames: list[dict[str, Any]] = []
        self._prev_mask: np.ndarray | None = None
        self._prev_rgb: np.ndarray | None = None

    def frame(self, t: float) -> Image.Image:
        speaking = any(line["startMs"] <= t * 1000 <= line["endMs"] for line in self.script)
        viseme = viseme_at(self.cues, t) if speaking else "X"
        pose = self.performance.pose(t, viseme)
        puppet, info = self.actor.draw(pose, self.scale, self.origin, (W, H))
        canvas = self.background.copy()
        canvas.alpha_composite(puppet)
        rgb = Image.fromarray(brow_draw.scrub_fringe(np.asarray(canvas.convert("RGB")), np.asarray(self.background.convert("RGB"))))
        row = inspect(rgb, pose, info, t, speaking)
        widths = []
        for name in (pose.view, pose.blend_from, pose.blend_to):
            if name and name in self.actor.views:
                hx0, _hy0, hx1, _hy1 = self.actor.head_box(name)
                widths.append(hx1 - hx0)
        row["turnShare"] = round(abs(pose.turn) / max(1.0, max(widths) if widths else 1.0), 4)
        mask = silhouette(rgb, self.background)
        row.update(swap_step(self._prev_mask, mask, int(info["head"][3])))
        row["turning"] = bool(pose.blend_to)
        row.update(smear_score(np.asarray(rgb), self.background))
        if row["smear"]:
            row.update(smear_score(np.asarray(rgb), self.background, self._smear_sprites(pose)))
        if row["smear"]:
            row["defects"].append("smear")
        row.update(brow_stain_score(np.asarray(rgb), rest_brow_boxes(self.actor, pose, self.scale, self.origin)))
        if row["browStain"]:
            row["defects"].append("brow_stain")
        row.update(hair_fringe_score(np.asarray(rgb), self.background))
        if row["hairFringe"]:
            row["defects"].append("hair_fringe")
        row.update(brow_ghost_score(
            np.asarray(rgb),
            rest_brow_boxes(self.actor, pose, self.scale, self.origin),
            brow_boxes(self.actor, pose, self.scale, self.origin),
            actor=self.actor, pose=pose, scale=self.scale, origin=self.origin,
        ))
        if row["browGhost"]:
            row["defects"].append("brow_ghost")
        row.update(mouth_attached_score(self.frames[-1] if self.frames else None, row, pose.view))
        if row["mouthJump"]:
            row["defects"].append("mouth_attached")
        row.update(alpha_specks_score(np.asarray(rgb), self.background, np.asarray(puppet)))
        if row["alphaSpecks"]:
            row["defects"].append("alpha_specks")
        row.update(face_delta_score(self._prev_rgb, np.asarray(rgb), row["head"]))
        turning_now = bool(pose.blend_to) or bool(self.frames and self.frames[-1].get("turning"))
        if row["faceJump"] and turning_now:
            row["defects"].append("turn_smoothness")
        face = face_landmarks(self.actor, pose, info, self.scale, self.origin)
        row.update(seam_detect_score(np.asarray(rgb), np.asarray(puppet), self.background, face, row["mouth"]))
        if row["seam"]:
            row["defects"].append("seam_detect")
        row.update(blur_patch_score(np.asarray(rgb), self.background, face, row["mouth"]))
        if row["blur"]:
            row["defects"].append("blur_patch")
        bare = self._bare(pose)
        row.update(head_preserved_score(np.asarray(rgb), bare, face, row["mouth"], row["head"]))
        if row["headChanged"]:
            row["defects"].append("head_preserved")
        if pose.blend_to:
            row.update(self._ghost(np.asarray(rgb), pose, info))
            if row["ghost"]:
                row["defects"].append("ghost")
        self._prev_mask = mask
        self._prev_rgb = np.asarray(rgb)
        self.frames.append(row)
        return rgb

    def _ghost(self, frame: np.ndarray, pose: puppet_actor.Pose, info: dict[str, Any]) -> dict[str, Any]:
        warped_a, warped_b = self.actor.turn_pair(pose, self.scale, self.origin, (W, H))
        plate_a = self._composite(warped_a)
        plate_b = self._composite(warped_b)
        box = info["head"]
        return ghost_score(frame, plate_a, plate_b, box)

    def _bare(self, pose: puppet_actor.Pose) -> np.ndarray:
        """The same frame with the mouth left off. The outline walk stays the mouthed one."""
        bare = puppet_actor.Pose(
            view=pose.view, lids=pose.lids, gaze=pose.gaze, viseme=pose.viseme,
            expression=pose.expression, brows=pose.brows, rot=pose.rot,
            dx=pose.dx, dy=pose.dy, breath=pose.breath, turn=pose.turn, follow=pose.follow,
            tilt=pose.tilt, blend_from=pose.blend_from, blend_to=pose.blend_to, blend=pose.blend,
            mouth=False,
        )
        puppet, _info = self.actor.draw(bare, self.scale, self.origin, (W, H))
        return self._composite(np.asarray(puppet))

    def _composite(self, puppet: np.ndarray) -> np.ndarray:
        canvas = self.background.copy()
        canvas.alpha_composite(Image.fromarray(puppet, "RGBA"))
        plate = np.asarray(self.background.convert("RGB"))
        return brow_draw.scrub_fringe(np.asarray(canvas.convert("RGB")), plate)

    def _smear_sprites(self, pose: puppet_actor.Pose) -> list[np.ndarray]:
        """Held paintings of the views this frame may still be carrying."""
        views = []
        for view in (pose.view, pose.blend_from, pose.blend_to):
            if view and view not in views:
                views.append(view)
        plates = []
        for view in views:
            held = puppet_actor.Pose(
                view=view, lids=pose.lids, gaze=pose.gaze, viseme=pose.viseme,
                expression=pose.expression, brows=pose.brows, rot=pose.rot,
                dx=pose.dx, dy=pose.dy, breath=pose.breath, turn=pose.turn, follow=pose.follow,
                tilt=pose.tilt, blend_from="", blend_to="", blend=0.0, mouth=pose.mouth,
            )
            puppet, _info = self.actor.draw(held, self.scale, self.origin, (W, H))
            plates.append(self._composite(np.asarray(puppet)))
        return plates


def inspect(frame: Image.Image, pose: puppet_actor.Pose, info: dict[str, Any], t: float, speaking: bool) -> dict[str, Any]:
    """What this frame must keep: brows, both eyes, one anchored mouth, a planted head."""
    pixels = np.asarray(frame.convert("RGB"))
    head = [int(v) for v in info["head"]]
    mouth = [int(v) for v in info["mouth"]]
    x0, y0, x1, y1 = (max(0, head[0]), max(0, head[1]), min(W, head[2]), min(H, head[3]))
    face = pixels[y0:y1, x0:x1]
    brow_band = face[: max(1, int(face.shape[0] * 0.42))]
    brow_dark = (brow_band.max(axis=2) < 120) & (brow_band.min(axis=2) < 90)
    eye_band = face[int(face.shape[0] * 0.28): int(face.shape[0] * 0.62)]
    sclera = (eye_band[..., 0] > 180) & (eye_band[..., 1] > 170) & (eye_band[..., 2] > 160)
    mouth_inside = mouth[0] >= head[0] - 4 and mouth[2] <= head[2] + 4 and mouth[1] >= head[1] and mouth[3] <= head[3] + 8
    opening = max(0, mouth[3] - mouth[1])
    defects = []
    if int(brow_dark.sum()) < 40:
        defects.append("brows_missing")
    if pose.lids == "open" and int(sclera.sum()) < 12:
        defects.append("eyes_incomplete")
    if not mouth_inside:
        defects.append("mouth_off_face")
    if opening > 46 * H / 720:
        defects.append("mouth_too_open")
    if mouth[2] <= mouth[0] or mouth[3] <= mouth[1]:
        defects.append("mouth_missing")
    return {
        "t": round(t, 3),
        "view": pose.view,
        "lids": pose.lids,
        "viseme": pose.viseme,
        "speaking": speaking,
        "head": head,
        "mouth": mouth,
        "browPixels": int(brow_dark.sum()),
        "scleraPixels": int(sclera.sum()),
        "mouthOpening": opening,
        "blend": round(pose.blend, 3),
        "turn": round(float(pose.turn), 3),
        "tilt": round(float(pose.tilt), 3),
        "follow": round(float(pose.follow), 3),
        "turnShare": 0.0,
        "mouthAnchor": [round(float(v), 2) for v in info.get("mouthAnchor", (
            (mouth[0] + mouth[2]) / 2.0, (mouth[1] + mouth[3]) / 2.0
        ))],
        "collar": [round(float(v), 3) for v in info.get("collar", (0.0, 0.0))],
        "defects": defects,
    }


def silhouette(frame: Image.Image, background: Image.Image) -> np.ndarray:
    """Pixels that are not the library set. Same threshold the swap check uses."""
    drawn = np.asarray(frame.convert("RGB"), dtype=np.int16)
    plate = np.asarray(background.convert("RGB"), dtype=np.int16)
    return np.abs(drawn - plate).max(axis=2) > 18


def _edges(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    present = mask.any(axis=1)
    left = np.argmax(mask, axis=1).astype(np.float32)
    right = (mask.shape[1] - 1 - np.argmax(mask[:, ::-1], axis=1)).astype(np.float32)
    left[~present] = np.nan
    right[~present] = np.nan
    return left, right


def swap_step(previous: np.ndarray | None, mask: np.ndarray, chin: int) -> dict[str, float | None]:
    """IoU and shoulder/torso edge travel against the previous frame."""
    if previous is None:
        return {"silhouetteIou": None, "edgePx": None}
    union = np.logical_or(previous, mask).sum()
    iou = float(np.logical_and(previous, mask).sum() / union) if union else 1.0
    left_a, right_a = _edges(previous)
    left_b, right_b = _edges(mask)
    both = ~np.isnan(left_a) & ~np.isnan(left_b)
    rows = np.arange(mask.shape[0])
    body = both & (rows >= max(0, chin))
    if not body.any():
        edge = 0.0
    else:
        edge = float(np.nanmax(np.maximum(np.abs(left_a[body] - left_b[body]), np.abs(right_a[body] - right_b[body]))))
    return {"silhouetteIou": round(iou, 4), "edgePx": round(edge, 2)}


def _face_error(frame: np.ndarray, ref: np.ndarray, box: list[float]) -> float:
    x0, y0, x1, y1 = (int(v) for v in box)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(frame.shape[1], x1), min(frame.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    delta = frame[y0:y1, x0:x1].astype(np.float32) - ref[y0:y1, x0:x1].astype(np.float32)
    return float(np.mean(np.abs(delta)))


def _face_crop(frame: np.ndarray, box: list[float]) -> np.ndarray | None:
    x0, y0, x1, y1 = (int(v) for v in box)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(frame.shape[1], x1), min(frame.shape[0], y1)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    return frame[y0:y1, x0:x1]


def _face_edges(frame: np.ndarray, box: list[float]) -> np.ndarray | None:
    """Internal face edges: brow, eye, mustache, and the other drawn strokes."""
    crop = _face_crop(frame, box)
    if crop is None:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 40, 110)
    margin = 4
    edges[:margin] = 0
    edges[-margin:] = 0
    edges[:, :margin] = 0
    edges[:, -margin:] = 0
    return edges


def _edge_cover(source: np.ndarray, dest: np.ndarray, radius: int = 3) -> float:
    """Share of ``source`` edge pixels that land on an edge in ``dest``."""
    ink = source > 0
    if not ink.any():
        return 0.0
    near = cv2.dilate(dest, np.ones((radius * 2 + 1, radius * 2 + 1), np.uint8))
    return float((ink & (near > 0)).sum() / ink.sum())


def _doubled_edges(frame: np.ndarray, view_a: np.ndarray, view_b: np.ndarray, box: list[float]) -> dict[str, Any]:
    """True when the face carries the unique strokes of both views at once."""
    edges_a = _face_edges(view_a, box)
    edges_b = _face_edges(view_b, box)
    edges_f = _face_edges(frame, box)
    if edges_a is None or edges_b is None or edges_f is None:
        return {"ghostDoubled": False, "ghostCoverA": 0.0, "ghostCoverB": 0.0}
    near_a = cv2.dilate(edges_a, np.ones((7, 7), np.uint8))
    near_b = cv2.dilate(edges_b, np.ones((7, 7), np.uint8))
    unique_a = np.where((edges_a > 0) & (near_b == 0), 255, 0).astype(np.uint8)
    unique_b = np.where((edges_b > 0) & (near_a == 0), 255, 0).astype(np.uint8)
    cover_a = _edge_cover(unique_a, edges_f)
    cover_b = _edge_cover(unique_b, edges_f)
    doubled = int((unique_a > 0).sum()) >= 40 and int((unique_b > 0).sum()) >= 40 and cover_a >= 0.5 and cover_b >= 0.5
    return {
        "ghostDoubled": doubled,
        "ghostCoverA": round(cover_a, 3),
        "ghostCoverB": round(cover_b, 3),
    }


def _figure_mask(frame: np.ndarray, background: Image.Image | np.ndarray) -> np.ndarray:
    """Largest blob that is not the library set."""
    plate = np.asarray(background.convert("RGB") if isinstance(background, Image.Image) else background, dtype=np.int16)
    drawn = np.asarray(frame)
    if drawn.ndim == 3 and drawn.shape[2] == 4:
        drawn = drawn[..., :3]
    mask = (np.abs(drawn.astype(np.int16) - plate).max(axis=2) > 18).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return mask.astype(bool)
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == index


def _hair_shelves(frame: np.ndarray, background: Image.Image | np.ndarray) -> list[dict[str, Any]]:
    """Short hair shelves: one contour jumps out, holds for a few rows, then snaps back.

    A cel strand tip rises over several rows. A scanline smear jumps on one row and returns.
    The shelf has to be hair-coloured, so a dark outline step is not a smear.
    """
    drawn = np.asarray(frame)
    if drawn.ndim == 3 and drawn.shape[2] == 4:
        drawn = drawn[..., :3]
    mask = _figure_mask(drawn, background)
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return []
    scale = H / 1080
    y0 = int(rows[0])
    y1 = min(H - 1, y0 + int(round(190 * scale)))
    x0 = int(round(620 * W / 1920))
    x1 = int(round(1320 * W / 1920))
    jump_need = 8 * scale
    back_need = 24 * scale
    flat = 6 * scale
    hair = (drawn.max(axis=2) > 140) & ((drawn.max(axis=2) - drawn.min(axis=2)) < 80)
    found: list[dict[str, Any]] = []
    for sign, pick, side in ((-1.0, 0, "L"), (1.0, -1, "R")):
        edge = np.full(y1 - y0, np.nan)
        for index, y in enumerate(range(y0, y1)):
            xs = np.flatnonzero(mask[y, x0:x1])
            if xs.size >= 4:
                edge[index] = float(xs[pick] + x0)
        index = 1
        while index < len(edge) - 2:
            if np.isnan(edge[index - 1]) or np.isnan(edge[index]):
                index += 1
                continue
            jump = sign * (edge[index] - edge[index - 1])
            if jump < jump_need or jump > 80 * scale:
                index += 1
                continue
            end = index
            base = edge[index]
            while end + 1 < len(edge) and not np.isnan(edge[end + 1]) and abs(edge[end + 1] - base) <= flat:
                end += 1
            thick = end - index + 1
            if thick > 6:
                index = end + 1
                continue
            back = 0.0
            for step in range(1, 4):
                if end + step < len(edge) and not np.isnan(edge[end + step]):
                    back = max(back, sign * (edge[end] - edge[end + step]))
            if back >= back_need:
                hair_frac = 0.0
                for plateau in range(index, end + 1):
                    y = y0 + plateau
                    tip = int(edge[plateau])
                    if side == "R":
                        span = hair[y, max(0, tip - 17): tip + 1]
                    else:
                        span = hair[y, tip: min(W, tip + 18)]
                    if span.size:
                        hair_frac = max(hair_frac, float(span.mean()))
                if hair_frac >= 0.62:
                    found.append({
                        "side": side,
                        "row": y0 + index,
                        "jump": round(float(jump), 1),
                        "back": round(float(back), 1),
                        "hair": round(hair_frac, 2),
                    })
            index = max(end + 1, index + 1)
    return found


def _shelf_on_sprite(shelf: dict[str, Any], sprites: list[dict[str, Any]]) -> bool:
    """A shelf the held painting already draws is the strand, not a smear."""
    for sprite in sprites:
        if sprite["side"] != shelf["side"]:
            continue
        if abs(sprite["row"] - shelf["row"]) <= 16 and shelf["jump"] <= sprite["jump"] + 6:
            return True
    return False


def _stage_box(
    image: Image.Image, xy: tuple[int, int], fit: tuple[float, float, float], scale: float, origin: tuple[float, float],
) -> tuple[float, float, float, float]:
    scale_f, ox, oy = fit
    ink = image.getchannel("A").point(lambda value: 255 if value > 24 else 0).getbbox()
    if ink is None:
        x0i, y0i, x1i, y1i = 0, 0, image.width, image.height
    else:
        x0i, y0i, x1i, y1i = ink
    x, y = xy
    x0 = ((x + x0i) * scale_f + ox) * scale + origin[0]
    y0 = ((y + y0i) * scale_f + oy) * scale + origin[1]
    x1 = ((x + x1i) * scale_f + ox) * scale + origin[0]
    y1 = ((y + y1i) * scale_f + oy) * scale + origin[1]
    return (x0, y0, x1, y1)


def rest_brow_boxes(
    actor: puppet_actor.Actor, pose: puppet_actor.Pose, scale: float, origin: tuple[float, float],
) -> list[tuple[float, float, float, float]]:
    """Where the rest brows sit, so a raised brow uncovers the original stroke."""
    view = actor.views[pose.view]
    parts = getattr(view, "rest_brows", None) or view.parts
    boxes = []
    for side in ("brow_left", "brow_right"):
        if side not in parts:
            continue
        image, xy = parts[side]
        boxes.append(_stage_box(image, xy, view.fit, scale, origin))
    return boxes


def brow_boxes(
    actor: puppet_actor.Actor, pose: puppet_actor.Pose, scale: float, origin: tuple[float, float],
) -> list[tuple[float, float, float, float]]:
    """Posed brow sprites in stage pixels. A raised brow uncovers the rest stroke."""
    view = actor.views[pose.view]
    boxes = []
    for index, side in enumerate(("brow_left", "brow_right")):
        if side not in view.parts:
            continue
        lift, angle = pose.brows[index]
        image, xy = view.brow_image(side, lift, angle)
        boxes.append(_stage_box(image, xy, view.fit, scale, origin))
    return boxes


def _brow_ink_mask(
    actor: puppet_actor.Actor, pose: puppet_actor.Pose, scale: float, origin: tuple[float, float], *, rest: bool,
) -> np.ndarray:
    """Stage mask of the rest or posed brow strokes."""
    mask = np.zeros((H, W), np.uint8)
    view = actor.views[pose.view]
    scale_f, ox, oy = view.fit
    parts = getattr(view, "rest_brows", None) or view.parts
    for index, side in enumerate(("brow_left", "brow_right")):
        if rest:
            if side not in parts:
                continue
            image, xy = parts[side]
        else:
            if side not in view.parts:
                continue
            image, xy = view.brow_image(side, *pose.brows[index])
        alpha = np.asarray(image.getchannel("A"))
        ys, xs = np.nonzero(alpha > 24)
        if xs.size == 0:
            continue
        sx = np.rint(((xy[0] + xs) * scale_f + ox) * scale + origin[0]).astype(int)
        sy = np.rint(((xy[1] + ys) * scale_f + oy) * scale + origin[1]).astype(int)
        keep = (sx >= 0) & (sx < W) & (sy >= 0) & (sy < H)
        mask[sy[keep], sx[keep]] = 255
    return cv2.dilate(mask, np.ones((3, 3), np.uint8))


def brow_ghost_score(
    frame: np.ndarray,
    rest_boxes: list[tuple[float, float, float, float]],
    posed_boxes: list[tuple[float, float, float, float]],
    actor: puppet_actor.Actor | None = None,
    pose: puppet_actor.Pose | None = None,
    scale: float = 1.0,
    origin: tuple[float, float] = (0.0, 0.0),
) -> dict[str, Any]:
    """Fail when the uncovered original-brow region still differs from the forehead."""
    drawn = np.asarray(frame)
    if drawn.ndim == 3 and drawn.shape[2] == 4:
        drawn = drawn[..., :3]
    lum = drawn.astype(np.float32).mean(axis=2)
    edges = cv2.Canny(drawn, 40, 110)
    height, width = lum.shape
    worst_lum = 0.0
    worst_edge = 0.0
    area = 0
    stained = False
    if actor is not None and pose is not None and pose.blend_to:
        return {"browGhost": False, "browGhostLum": 0.0, "browGhostEdge": 0.0, "browGhostArea": 0}
    if actor is not None and pose is not None:
        rest = _brow_ink_mask(actor, pose, scale, origin, rest=True) > 0
        posed = cv2.dilate(
            _brow_ink_mask(actor, pose, scale, origin, rest=False), np.ones((7, 7), np.uint8),
        ) > 0
        uncovered = rest & ~posed
        # The rest stroke sits on the lid crease. A blink darkens that crease; the ghost is the forehead above it.
        face = face_landmarks(actor, pose, {"head": [0, 0, 0, H]}, scale, origin)
        lid = np.arange(height)[:, None] >= int(face["eyeY"] - 6)
        forehead = uncovered & ~lid & (lum > 145) & (lum < 215)
        # Drop the fringe of the raised stroke. That fringe is brow ink, not the uncovered forehead.
        forehead = cv2.erode(forehead.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        # A one-pixel ease is not a raised brow. Score the stroke only once it has left its rest place.
        if int(forehead.sum()) >= 80:
            # Compare with forehead skin. The brow stroke, the lid crease, and the hair edge are not that skin.
            near_brow = cv2.dilate((rest | posed).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
            ring = cv2.dilate(forehead.astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool) & ~near_brow & ~lid
            skin = ring & (lum > 150) & (lum < 205)
            if int(skin.sum()) >= 12:
                ref_l = float(np.median(lum[skin]))
                ref_e = float(edges[skin].mean())
                d_lum = float(abs(float(np.median(lum[forehead])) - ref_l))
                d_edge = float(abs(float(edges[forehead].mean()) - ref_e))
                area = int(forehead.sum())
                uncovered = forehead
                worst_lum, worst_edge = d_lum, d_edge
                # A leftover pale stroke sits several luminance steps off the neighbouring forehead.
                if d_lum >= 4.0 or d_edge >= 10.0:
                    stained = True
        return {
            "browGhost": stained,
            "browGhostLum": round(worst_lum, 2),
            "browGhostEdge": round(worst_edge, 2),
            "browGhostArea": area,
        }
    for rest, posed in zip(rest_boxes, posed_boxes):
        rx0, ry0, rx1, ry1 = (int(round(v)) for v in rest)
        px0, py0, px1, py1 = (int(round(v)) for v in posed)
        ya, yb = max(0, ry0 - 1), min(height, ry1 + 2)
        xa, xb = max(0, rx0 - 1), min(width, rx1 + 1)
        if xb - xa < 4 or yb - ya < 4:
            continue
        # At rest the posed brow covers the rest stroke. The ghost only shows once the brow lifts.
        if py0 >= ry0 - 3 and py1 >= ry1 - 3:
            continue
        uncovered = np.zeros((yb - ya, xb - xa), bool)
        uncovered[:, :] = True
        # The raised brow covers part of the rest box. The ghost lives in the rest that is now bare.
        cx0, cy0 = max(0, px0 - xa - 1), max(0, py0 - ya - 1)
        cx1, cy1 = min(xb - xa, px1 - xa + 1), min(yb - ya, py1 - ya + 1)
        if cx1 > cx0 and cy1 > cy0:
            uncovered[cy0:cy1, cx0:cx1] = False
        if int(uncovered.sum()) < 12:
            continue
        # Local forehead: the skin immediately above the rest stroke, same columns.
        above0, above1 = max(0, ry0 - 14), max(0, ry0 - 2)
        if above1 <= above0:
            continue
        ref_l = float(np.median(lum[above0:above1, xa:xb]))
        ref_e = float(edges[above0:above1, xa:xb].mean())
        region_l = lum[ya:yb, xa:xb][uncovered]
        region_e = edges[ya:yb, xa:xb][uncovered]
        d_lum = float(abs(np.median(region_l) - ref_l))
        d_edge = float(abs(float(region_e.mean()) - ref_e))
        area = max(area, int(uncovered.sum()))
        worst_lum = max(worst_lum, d_lum)
        worst_edge = max(worst_edge, d_edge)
        # The uncovered original brow must match the forehead: luminance and edge both stay put.
        if d_lum >= 2.0 or d_edge >= 8.0:
            stained = True
    return {
        "browGhost": stained,
        "browGhostLum": round(worst_lum, 2),
        "browGhostEdge": round(worst_edge, 2),
        "browGhostArea": area,
    }


def mouth_attached_score(previous: dict[str, Any] | None, row: dict[str, Any], view: str) -> dict[str, Any]:
    """Fail a mouth whose centre leaves the view anchor between frames of the same view."""
    jump = 0.0
    attached = True
    if previous and previous.get("view") == view and not row.get("turning") and not previous.get("turning"):
        ax, ay = row["mouthAnchor"]
        bx, by = previous["mouthAnchor"]
        jump = float(((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5)
        attached = jump <= 2.0
    return {"mouthJump": not attached, "mouthJumpPx": round(jump, 3), "mouthView": view}


def alpha_specks_score(
    frame: np.ndarray, background: Image.Image | np.ndarray, puppet: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fail an isolated dark pixel or a dark halo outside the silhouette."""
    drawn = np.asarray(frame)
    plate = np.asarray(background.convert("RGB") if isinstance(background, Image.Image) else background)
    specks = brow_draw.isolated_dark_specks(drawn, plate)
    blobs = brow_draw.fringe_blobs(drawn, plate)
    halo = 0
    if puppet is not None and puppet.ndim == 3 and puppet.shape[2] == 4:
        alpha = puppet[..., 3]
        lum = puppet[..., :3].astype(np.float32).mean(axis=2)
        solid = alpha >= 128
        if int(solid.sum()) >= 32:
            body = cv2.erode(solid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            # Halo: a dark pixel that is not inside the eroded silhouette.
            halo = int(((alpha > 0) & ~body & (lum < 42) & (alpha < 160)).sum())
    count = int(specks.sum())
    return {
        "alphaSpecks": count > 0 or bool(blobs) or halo > 8,
        "alphaSpeckPx": count,
        "alphaHaloPx": halo,
        "alphaSpeckBlobs": len(blobs),
    }


def face_delta_score(previous: np.ndarray | None, frame: np.ndarray, head: list[int]) -> dict[str, Any]:
    """Fail a frame whose face changes more than the turn threshold against the previous frame."""
    if previous is None:
        return {"faceJump": False, "faceDeltaPx": 0, "faceDeltaShare": 0.0}
    x0, y0, x1, y1 = (max(0, head[0]), max(0, head[1]), min(frame.shape[1], head[2]), min(frame.shape[0], head[3]))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return {"faceJump": False, "faceDeltaPx": 0, "faceDeltaShare": 0.0}
    delta = np.abs(frame[y0:y1, x0:x1].astype(np.int16) - previous[y0:y1, x0:x1].astype(np.int16)).max(axis=2)
    changed = int((delta > 18).sum())
    area = max(1, (x1 - x0) * (y1 - y0))
    share = changed / area
    # A hard cut of the right painting measures 0.66 of the face. The slid swap stays under 0.63.
    limit = max(900, int(0.64 * area))
    return {"faceJump": changed > limit, "faceDeltaPx": changed, "faceDeltaShare": round(share, 4)}


def brow_stain_score(frame: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> dict[str, Any]:
    """Fail a pale patch beside a brow whose luminance and hue leave the neighbouring skin."""
    drawn = np.asarray(frame)
    if drawn.ndim == 3 and drawn.shape[2] == 4:
        drawn = drawn[..., :3]
    hsv = cv2.cvtColor(drawn, cv2.COLOR_RGB2HSV).astype(np.float32)
    lab = cv2.cvtColor(drawn, cv2.COLOR_RGB2LAB).astype(np.float32)
    lum = drawn.astype(np.float32).mean(axis=2)
    rgb = drawn.astype(np.int16)
    hue = np.degrees(np.arctan2(lab[..., 2] - 128.0, lab[..., 1] - 128.0))
    # Forehead skin only. The temple beside the hair is darker and is not the erased brow.
    skin = (lum > 168) & (lum < 224) & (rgb[..., 0] > rgb[..., 2] + 8) & (hsv[..., 1] > 40)
    scale = drawn.shape[0] / 1080.0
    reach = max(8, int(round(24 * scale)))
    worst = {"dLum": 0.0, "dHue": 0.0, "dSat": 0.0, "area": 0}
    stained = False
    height, width = lum.shape
    for x0, y0, x1, y1 in boxes:
        ya = max(0, int(y0) - int(round(2 * scale)))
        yb = min(height, int(y1) + int(round(4 * scale)))
        above0 = max(0, int(y0) - int(round(16 * scale)))
        above1 = max(0, int(y0) - int(round(2 * scale)))
        for xa, xb in (
            (max(0, int(x0) - reach), max(0, int(x0) - 1)),
            (min(width, int(x1) + 1), min(width, int(x1) + reach)),
        ):
            if xb - xa < 4 or yb - ya < 4:
                continue
            band = skin[ya:yb, xa:xb]
            if int(band.sum()) < 12:
                continue
            # Neighbour skin sits on the forehead just above this side of the brow.
            above = skin[above0:above1, xa:xb] if above1 > above0 else np.zeros((0, 0), bool)
            if above.size and int(above.sum()) >= 8:
                ref_l = float(np.median(lum[above0:above1, xa:xb][above]))
                ref_h = float(np.median(hue[above0:above1, xa:xb][above]))
                ref_s = float(np.median(hsv[above0:above1, xa:xb, 1][above]))
            else:
                ref_l = float(np.median(lum[ya:yb, xa:xb][band]))
                ref_h = float(np.median(hue[ya:yb, xa:xb][band]))
                ref_s = float(np.median(hsv[ya:yb, xa:xb, 1][band]))
            ll = lum[ya:yb, xa:xb]
            hh = hue[ya:yb, xa:xb]
            ss = hsv[ya:yb, xa:xb, 1]
            hue_gap = np.abs(hh - ref_h)
            hue_gap = np.minimum(hue_gap, 360.0 - hue_gap)
            hot = band & (ll >= ref_l + 6.0) & (ll >= 188.0) & ((ss <= ref_s - 4.0) | (hue_gap >= 1.0))
            count, labels, stats, _ = cv2.connectedComponentsWithStats(hot.astype(np.uint8), 8)
            for index in range(1, count):
                area = int(stats[index, cv2.CC_STAT_AREA])
                if area < max(12, int(round(16 * scale * scale))):
                    continue
                blob = labels == index
                d_lum = float(np.median(ll[blob]) - ref_l)
                d_sat = float(ref_s - np.median(ss[blob]))
                d_hue = float(abs(np.median(hh[blob]) - ref_h))
                d_hue = min(d_hue, 360.0 - d_hue)
                if d_lum >= 6.0 and (d_hue >= 1.0 or d_sat >= 6.0):
                    stained = True
                    if area > worst["area"]:
                        worst = {
                            "dLum": round(d_lum, 2),
                            "dHue": round(d_hue, 2),
                            "dSat": round(d_sat, 2),
                            "area": area,
                        }
    return {
        "browStain": stained,
        "browStainLum": worst["dLum"],
        "browStainHue": worst["dHue"],
        "browStainSat": worst["dSat"],
        "browStainArea": worst["area"],
    }


def hair_fringe_score(frame: np.ndarray, background: Image.Image | np.ndarray) -> dict[str, Any]:
    """Fail a small gray crumb that sits off the silhouette, disconnected from the head."""
    drawn = np.asarray(frame)
    plate = np.asarray(background.convert("RGB") if isinstance(background, Image.Image) else background)
    blobs = brow_draw.fringe_blobs(drawn, plate)
    area = int(sum(int(blob.sum()) for blob in blobs))
    return {"hairFringe": bool(blobs), "hairFringeCount": len(blobs), "hairFringeArea": area}


def smear_score(
    frame: np.ndarray, background: Image.Image | np.ndarray, sprites: list[np.ndarray] | tuple[()] = (),
) -> dict[str, Any]:
    """Fail a hair contour that has been sliced into a horizontal shelf the sprites do not draw."""
    shelves = _hair_shelves(frame, background)
    if sprites:
        refs = [shelf for sprite in sprites for shelf in _hair_shelves(sprite, background)]
        shelves = [shelf for shelf in shelves if not _shelf_on_sprite(shelf, refs)]
    worst = max(shelves, key=lambda shelf: (shelf["back"], shelf["jump"]), default=None)
    return {
        "smear": bool(shelves),
        "smearCount": len(shelves),
        "smearJump": 0.0 if worst is None else worst["jump"],
        "smearBack": 0.0 if worst is None else worst["back"],
    }


def ghost_score(frame: np.ndarray, view_a: np.ndarray, view_b: np.ndarray, box: list[float]) -> dict[str, Any]:
    """A face is a ghost when the mix explains it, or when both views' strokes are drawn."""
    err_a = _face_error(frame, view_a, box)
    err_b = _face_error(frame, view_b, box)
    mix = (view_a.astype(np.float32) + view_b.astype(np.float32)) * 0.5
    err_mix = _face_error(frame, mix, box)
    single = min(err_a, err_b)
    mixed = err_mix + 2.0 < single and single > 8.0
    doubled = _doubled_edges(frame, view_a, view_b, box)
    return {
        "ghost": mixed or doubled["ghostDoubled"],
        "ghostMixErr": round(err_mix, 2),
        "ghostSingleErr": round(single, 2),
        **doubled,
    }


SEAM_STEP = 12.0
SEAM_SPAN = 0.18
BLUR_RATIO = 0.42


def face_landmarks(
    actor: puppet_actor.Actor, pose: puppet_actor.Pose, info: dict[str, Any],
    scale: float, origin: tuple[float, float],
) -> dict[str, float]:
    """Eye line, eye middle and chin of this frame. Face height is chin minus the eye line."""
    view = actor.views[pose.view]
    fit = view.fit
    eye_x = (view.eye_x * fit[0] + fit[1]) * scale + origin[0]
    eye_y = (view.eye_y * fit[0] + fit[2]) * scale + origin[1]
    chin = float(info["head"][3])
    return {"eyeX": eye_x, "eyeY": eye_y, "chin": chin, "height": max(1.0, chin - eye_y)}


def _skin(frame: np.ndarray, background: Image.Image | np.ndarray, face: dict[str, float]) -> np.ndarray:
    """Lit skin near the cheek tone. Hair, the set, and the jacket stay out."""
    plate = np.asarray(background.convert("RGB") if isinstance(background, Image.Image) else background)
    drawn = np.abs(frame.astype(np.int16) - plate.astype(np.int16)).max(axis=2) > 18
    lab = cv2.cvtColor(frame, cv2.COLOR_RGB2LAB).astype(np.float32)
    unit = face["height"]
    y0, y1 = int(face["eyeY"] + 0.12 * unit), int(face["eyeY"] + 0.45 * unit)
    x0, x1 = int(face["eyeX"] - 0.60 * unit), int(face["eyeX"] + 0.60 * unit)
    y0, x0 = max(0, y0), max(0, x0)
    y1, x1 = min(frame.shape[0], y1), min(frame.shape[1], x1)
    patch = lab[y0:y1, x0:x1]
    warm = drawn[y0:y1, x0:x1] & (patch[..., 0] > 120)
    tone = np.median(patch[warm], axis=0) if warm.any() else np.array([180.0, 140.0, 140.0], np.float32)
    delta = np.linalg.norm(lab - tone, axis=2)
    skin = drawn & (delta < 24.0) & (lab[..., 0] > float(tone[0]) - 28.0)
    if int(skin.sum()) >= 200:
        skin = cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool) & drawn
    return skin


def _mustache(frame: np.ndarray, mouth: list[int], unit: float) -> np.ndarray:
    """Pale moustache hair above the mouth. A mouth that paints over it fails head_preserved."""
    mask = np.zeros(frame.shape[:2], bool)
    mx = (mouth[0] + mouth[2]) / 2.0
    y0 = max(0, int(mouth[1] - 0.28 * unit))
    y1 = min(frame.shape[0], int(mouth[1] + 0.02 * unit))
    x0 = max(0, int(mx - 0.32 * unit))
    x1 = min(frame.shape[1], int(mx + 0.32 * unit))
    if y1 <= y0 or x1 <= x0:
        return mask
    band = frame[y0:y1, x0:x1]
    sat = band.max(axis=2).astype(np.int16) - band.min(axis=2).astype(np.int16)
    # Lit skin beside the moustache is warm and darker in the blue channel. The hair itself is pale and nearly grey.
    mask[y0:y1, x0:x1] = (band.min(axis=2) > 145) & (sat < 36)
    return mask


def _flat_sides(light: np.ndarray, fixed: int, a0: int, a1: int, gap: int, axis: int) -> np.ndarray:
    """True where both sides of a step are flat skin. A nose shade is a slope, not a seam."""
    if axis == 0:
        before = light[fixed - gap - 2:fixed - gap, a0:a1]
        after = light[fixed + gap:fixed + gap + 2, a0:a1]
        if before.shape[0] < 2 or after.shape[0] < 2:
            return np.zeros(a1 - a0, bool)
        return (before.std(axis=0) < 8.0) & (after.std(axis=0) < 8.0)
    before = light[a0:a1, fixed - gap - 2:fixed - gap]
    after = light[a0:a1, fixed + gap:fixed + gap + 2]
    if before.shape[1] < 2 or after.shape[1] < 2:
        return np.zeros(a1 - a0, bool)
    return (before.std(axis=1) < 8.0) & (after.std(axis=1) < 8.0)


def _long_run(flags: np.ndarray) -> int:
    """Longest run. A gap of up to 3 pixels still belongs to the same straight seam."""
    best = run = gap = 0
    for flag in flags.tolist():
        if flag:
            run += gap + 1
            gap = 0
            best = max(best, run)
        elif run:
            gap += 1
            if gap > 3:
                run = gap = 0
        else:
            gap = 0
    return best


def seam_detect_score(
    frame: np.ndarray, puppet: np.ndarray, background: Image.Image | np.ndarray,
    face: dict[str, float], mouth: list[int],
) -> dict[str, Any]:
    """Fail a straight colour or luminance step along a face row or column."""
    drawn = np.asarray(frame)
    if drawn.ndim == 3 and drawn.shape[2] == 4:
        drawn = drawn[..., :3]
    light = cv2.cvtColor(drawn, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    plate = np.asarray(background.convert("RGB") if isinstance(background, Image.Image) else background)
    opaque = np.abs(drawn.astype(np.int16) - plate.astype(np.int16)).max(axis=2) > 18
    skin = cv2.erode((_skin(drawn, plate, face) & opaque).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    unit = face["height"]
    ignore = _mustache(drawn, mouth, unit)
    ignore[max(0, mouth[1] - 4):min(ignore.shape[0], mouth[3] + 4), max(0, mouth[0] - 4):min(ignore.shape[1], mouth[2] + 4)] = True
    ignore = cv2.dilate(ignore.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    # The eye line and the under-eye strokes are drawn features, like the mouth. A pasted seam is not.
    eye0 = max(0, int(face["eyeY"] - 0.08 * unit))
    eye1 = min(ignore.shape[0], int(face["eyeY"] + 0.20 * unit))
    ignore[eye0:eye1, :] = True
    skin &= ~ignore
    y0 = max(4, int(face["eyeY"] - 0.42 * unit))
    y1 = min(light.shape[0] - 4, int(face["chin"] - 0.10 * unit))
    x0 = max(4, int(face["eyeX"] - 0.42 * unit))
    x1 = min(light.shape[1] - 4, int(face["eyeX"] + 0.42 * unit))
    span = max(16, int(SEAM_SPAN * unit))
    worst = 0.0
    hits: list[str] = []
    gap = 4
    if y1 > y0 and x1 > x0:
        for y in range(y0, y1):
            step = np.abs(light[y + gap, x0:x1] - light[y - gap, x0:x1])
            live = skin[y, x0:x1] & opaque[y - gap, x0:x1] & opaque[y + gap, x0:x1]
            live &= _flat_sides(light, y, x0, x1, gap, axis=0)
            flagged = live & (step >= SEAM_STEP)
            wide = int(live.sum()) >= span and int(flagged.sum()) >= 0.55 * int(live.sum())
            if _long_run(flagged) >= span and wide and float(np.median(step[live])) >= SEAM_STEP:
                worst = max(worst, float(np.median(step[live])))
                hits.append(f"row {y}")
        for x in range(x0, x1):
            step = np.abs(light[y0:y1, x + gap] - light[y0:y1, x - gap])
            live = skin[y0:y1, x] & opaque[y0:y1, x - gap] & opaque[y0:y1, x + gap]
            live &= _flat_sides(light, x, y0, y1, gap, axis=1)
            flagged = live & (step >= SEAM_STEP)
            wide = int(live.sum()) >= span and int(flagged.sum()) >= 0.55 * int(live.sum())
            if _long_run(flagged) >= span and wide and float(np.median(step[live])) >= SEAM_STEP:
                worst = max(worst, float(np.median(step[live])))
                hits.append(f"col {x}")
    alpha = puppet[..., 3] if puppet.ndim == 3 and puppet.shape[2] == 4 else None
    if alpha is not None and x1 > x0:
        chin0 = max(1, int(face["chin"] - 0.12 * unit))
        chin1 = min(alpha.shape[0] - 1, int(face["chin"] + 0.08 * unit))
        chin_span = max(span, int(0.28 * unit))
        for y in range(chin0, chin1):
            drop = (alpha[y - 1, x0:x1] >= 200) & (alpha[y, x0:x1] < 40)
            run = _long_run(drop)
            if run >= chin_span:
                hits.append(f"chin row {y}")
                worst = max(worst, float(run))
    return {
        "seam": bool(hits),
        "seamStep": round(worst, 2),
        "seamHits": hits[:6],
    }


def blur_patch_score(
    frame: np.ndarray, background: Image.Image | np.ndarray, face: dict[str, float], mouth: list[int],
) -> dict[str, Any]:
    """Fail mouth skin that is softer than the cheek beside it."""
    drawn = np.asarray(frame)
    if drawn.ndim == 3 and drawn.shape[2] == 4:
        drawn = drawn[..., :3]
    light = cv2.cvtColor(drawn, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(light, cv2.CV_32F)
    unit = face["height"]
    mx = (mouth[0] + mouth[2]) / 2.0
    my = (mouth[1] + mouth[3]) / 2.0
    skin = _skin(drawn, background, face)
    mouth_m = np.zeros(light.shape, bool)
    mouth_m[max(0, int(my - 0.08 * unit)):int(my + 0.10 * unit), max(0, int(mx - 0.16 * unit)):int(mx + 0.16 * unit)] = True
    mouth_m &= skin
    cheek = np.zeros(light.shape, bool)
    cheek[max(0, int(my - 0.06 * unit)):int(my + 0.12 * unit), max(0, int(mx - 0.38 * unit)):int(mx - 0.20 * unit)] = True
    cheek[max(0, int(my - 0.06 * unit)):int(my + 0.12 * unit), max(0, int(mx + 0.20 * unit)):int(mx + 0.38 * unit)] = True
    cheek &= skin
    lab = cv2.cvtColor(drawn, cv2.COLOR_RGB2LAB)[..., 0]
    if mouth_m.any():
        mouth_m &= lab >= float(np.median(lab[mouth_m])) - 16
    if cheek.any():
        cheek &= lab >= float(np.median(lab[cheek])) - 16
    if int(mouth_m.sum()) < 30 or int(cheek.sum()) < 30:
        return {"blur": False, "blurRatio": None, "blurMouth": int(mouth_m.sum()), "blurCheek": int(cheek.sum())}
    ratio = float(lap[mouth_m].var()) / max(float(lap[cheek].var()), 1e-3)
    return {
        "blur": ratio < BLUR_RATIO,
        "blurRatio": round(ratio, 3),
        "blurMouth": int(mouth_m.sum()),
        "blurCheek": int(cheek.sum()),
    }


def head_preserved_score(
    frame: np.ndarray, bare: np.ndarray, face: dict[str, float], mouth: list[int], head: list[int],
) -> dict[str, Any]:
    """Outside the mouth mask, the head stays the pixels drawn without the mouth. A changed moustache fails."""
    drawn = np.asarray(frame)
    reference = np.asarray(bare)
    if drawn.shape != reference.shape:
        return {"headChanged": True, "headChangedPx": -1}
    changed = np.any(drawn != reference, axis=2)
    unit = face["height"]
    mx = (mouth[0] + mouth[2]) / 2.0
    my = (mouth[1] + mouth[3]) / 2.0
    allowed = np.zeros(changed.shape, bool)
    x0, x1 = max(0, int(mx - 0.22 * unit)), min(changed.shape[1], int(mx + 0.22 * unit))
    y0, y1 = max(0, int(my - 0.10 * unit)), min(changed.shape[0], int(my + 0.14 * unit))
    allowed[y0:y1, x0:x1] = True
    allowed[max(0, mouth[1] - 3):min(changed.shape[0], mouth[3] + 4), max(0, mouth[0] - 3):min(changed.shape[1], mouth[2] + 4)] = True
    allowed = cv2.dilate(allowed.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
    allowed &= ~_mustache(reference, mouth, unit)
    hx0, hy0, hx1, hy1 = (max(0, head[0]), max(0, head[1]), min(changed.shape[1], head[2]), min(changed.shape[0], head[3]))
    region = np.zeros(changed.shape, bool)
    region[hy0:hy1, hx0:hx1] = True
    outside = changed & region & ~allowed
    count = int(outside.sum())
    return {"headChanged": count > 0, "headChangedPx": count}


def judge(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Fail the clip when a held view lets the head bounce, a frame lost a part, a view jumps, a face is doubled, or a hair contour is sliced into scanline shelves."""
    defects = [defect for row in rows for defect in row["defects"]]
    bounce = 0.0
    previous = None
    swaps = []
    for index, row in enumerate(rows):
        head = row["head"]
        cy = (head[1] + head[3]) / 2
        if previous and previous["view"] == row["view"] and row["speaking"] and previous["speaking"]:
            bounce = max(bounce, abs(cy - previous["cy"]))
        turning = bool(row.get("turning") or (previous and previous.get("turning")))
        changed = bool(previous and previous["view"] != row["view"])
        if previous and (turning or changed) and row.get("edgePx") is not None:
            if row["silhouetteIou"] < IOU_MIN:
                defects.append("silhouette_iou")
            if row["edgePx"] > EDGE_PX:
                defects.append("silhouette_jump")
            if changed or (previous.get("turning") and not row.get("turning")):
                swaps.append({
                    "frame": index,
                    "iou": row["silhouetteIou"],
                    "edgePx": row["edgePx"],
                })
        previous = {"view": row["view"], "speaking": row["speaking"], "cy": cy, "turning": row.get("turning")}
    views = []
    for row in rows:
        if not views or views[-1] != row["view"]:
            views.append(row["view"])
    if views[:5] != list(SEQUENCE):
        defects.append("view_sequence")
    smooth = turn_smoothness_report(rows)
    if smooth["turns"] and not smooth["pass"]:
        defects.append("turn_smoothness")
    if bounce > 2.5 * H / 720:
        defects.append("head_bounce")
    blinks = sum(1 for row in rows if row["lids"] != "open")
    if blinks < 2:
        defects.append("no_blink")
    turn_rows = [row for row in rows if row.get("edgePx") is not None and (row.get("turning") or row.get("blend"))]
    return {
        "pass": not defects,
        "frames": len(rows),
        "width": W,
        "height": H,
        "views": views,
        "headBouncePx": round(bounce, 3),
        "blinkFrames": blinks,
        "swapIouMin": min((row["silhouetteIou"] for row in turn_rows), default=None),
        "swapEdgePx": max((row["edgePx"] for row in turn_rows), default=None),
        "ghostFrames": sum(1 for row in rows if row.get("ghost")),
        "smearFrames": sum(1 for row in rows if row.get("smear")),
        "smearJump": max((row.get("smearJump") or 0.0 for row in rows), default=0.0),
        "smearBack": max((row.get("smearBack") or 0.0 for row in rows), default=0.0),
        "browStainFrames": sum(1 for row in rows if row.get("browStain")),
        "browStainLum": max((row.get("browStainLum") or 0.0 for row in rows), default=0.0),
        "browStainHue": max((row.get("browStainHue") or 0.0 for row in rows), default=0.0),
        "browStainArea": max((row.get("browStainArea") or 0 for row in rows), default=0),
        "hairFringeFrames": sum(1 for row in rows if row.get("hairFringe")),
        "hairFringeCount": max((row.get("hairFringeCount") or 0 for row in rows), default=0),
        "hairFringeArea": max((row.get("hairFringeArea") or 0 for row in rows), default=0),
        "seamFrames": sum(1 for row in rows if row.get("seam")),
        "seamStep": max((row.get("seamStep") or 0.0 for row in rows), default=0.0),
        "blurFrames": sum(1 for row in rows if row.get("blur")),
        "blurRatioMin": min((row["blurRatio"] for row in rows if row.get("blurRatio") is not None), default=None),
        "headChangedFrames": sum(1 for row in rows if row.get("headChanged")),
        "headChangedPx": max((row.get("headChangedPx") or 0 for row in rows), default=0),
        "browGhostFrames": sum(1 for row in rows if row.get("browGhost")),
        "browGhostLum": max((row.get("browGhostLum") or 0.0 for row in rows), default=0.0),
        "browGhostEdge": max((row.get("browGhostEdge") or 0.0 for row in rows), default=0.0),
        "mouthJumpFrames": sum(1 for row in rows if row.get("mouthJump")),
        "mouthJumpPx": max((row.get("mouthJumpPx") or 0.0 for row in rows), default=0.0),
        "alphaSpeckFrames": sum(1 for row in rows if row.get("alphaSpecks")),
        "alphaSpeckPx": max((row.get("alphaSpeckPx") or 0 for row in rows), default=0),
        "faceDeltaPx": max((row.get("faceDeltaPx") or 0 for row in rows), default=0),
        "turnSmooth": turn_smoothness_report(rows),
        "swaps": swaps,
        "defects": sorted(set(defects)),
        "badFrames": [row for row in rows if row["defects"]][:12],
    }


def turn_smoothness_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure each view change: spread, slide, swap on the peak, overshoot, settle, collar."""
    turns = []
    index = 0
    while index < len(rows):
        if not rows[index].get("turning"):
            index += 1
            continue
        start = index
        while index < len(rows) and rows[index].get("turning"):
            index += 1
        window = rows[max(0, start - 8): min(len(rows), index + 8)]
        turns.append(_one_turn(window, start))
    failed = [turn for turn in turns if not turn["pass"]]
    return {"pass": not failed, "turns": turns, "failed": len(failed)}


def _one_turn(window: list[dict[str, Any]], start: int) -> dict[str, Any]:
    swaps = [i for i in range(1, len(window)) if window[i]["view"] != window[i - 1]["view"]]
    if not swaps:
        return {"pass": False, "reason": "no_swap", "start": start}
    swap = swaps[0]
    before = window[max(0, swap - 6): swap]
    after = window[swap: min(len(window), swap + 7)]
    spread = sum(1 for row in window if abs(row.get("turn") or 0) > 0.4 or abs(row.get("tilt") or 0) > 0.05)
    peak = max(window, key=lambda row: abs(row.get("turn") or 0))
    peak_at = window.index(peak)
    share = float(window[swap].get("turnShare") or 0.0)
    overshoot = any((row.get("turn") or 0) * (window[swap].get("turn") or 0) < 0 for row in after[1:])
    settle = 0
    for row in after:
        if abs(row.get("turn") or 0) > 0.35:
            settle += 1
        elif settle:
            break
    collar = max(abs(row.get("follow") or 0) for row in window)
    tilt = max(abs(row.get("tilt") or 0) for row in window)
    jump = max((row.get("faceDeltaPx") or 0) for row in window)
    ok = (
        spread >= 6
        and 0.04 <= share <= 0.06
        and peak_at == swap
        and overshoot
        and 4 <= settle <= 6
        and collar > 0.4
        and tilt >= 1.5
        and all(not row.get("faceJump") for row in window)
        and len(before) >= 5
    )
    return {
        "pass": ok,
        "start": start,
        "spread": spread,
        "share": round(share, 4),
        "peakAtSwap": peak_at == swap,
        "overshoot": overshoot,
        "settle": settle,
        "collar": round(collar, 3),
        "tilt": round(tilt, 3),
        "faceDeltaPx": jump,
        "swapView": window[swap]["view"],
    }


def contact_sheet(show: Isolated) -> Image.Image:
    """Each view, with a closed mouth, an open mouth, a blink and a raised brow."""
    columns = (
        ("X", "open", "neutral"),
        ("D", "open", "neutral"),
        ("B", "open", "surprised"),
        ("X", "closed", "neutral"),
        ("F", "half", "happy"),
    )
    cell_w, cell_h = 320, 180
    sheet = Image.new("RGB", (cell_w * len(columns), cell_h * len(SEQUENCE[:3])), (36, 28, 22))
    draw = ImageDraw.Draw(sheet)
    for row, view in enumerate(("front", "left", "right")):
        for col, (viseme, lids, emotion) in enumerate(columns):
            brows = puppet_actor.BROWS[emotion]
            pose = puppet_actor.Pose(view=view, lids=lids, viseme=viseme, brows=brows)
            puppet, _info = show.actor.draw(pose, show.scale, show.origin, (W, H))
            canvas = show.background.copy()
            canvas.alpha_composite(puppet)
            cleaned = brow_draw.scrub_fringe(np.asarray(canvas.convert("RGB")), np.asarray(show.background.convert("RGB")))
            tile = Image.fromarray(cleaned).resize((cell_w, cell_h), Image.Resampling.LANCZOS)
            sheet.paste(tile, (col * cell_w, row * cell_h))
            draw.text((col * cell_w + 8, row * cell_h + 6), f"{view} {viseme} {lids} {emotion}", fill=(255, 236, 210))
    return sheet


def encode(show: Isolated, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(show.audio),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "veryfast",
        "-c:a", "aac", "-shortest", str(output),
    ]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    count = max(1, math.ceil(show.duration_s * FPS))
    try:
        for index in range(count):
            proc.stdin.write(show.frame(index / FPS).tobytes())
    finally:
        proc.stdin.close()
        code = proc.wait()
    if code:
        raise SystemExit(f"ffmpeg exited {code}")


def render(pack: Path, audio: Path, out_dir: Path) -> dict[str, Any]:
    show = Isolated(pack, audio)
    video = out_dir / "einstein_isolated.mp4"
    encode(show, video)
    sheet = contact_sheet(show)
    sheet_path = out_dir / "einstein_isolated_contact.png"
    sheet.save(sheet_path)
    report = judge(show.frames)
    report["video"] = str(video)
    report["contact"] = str(sheet_path)
    report["pack"] = str(pack)
    qa_path = out_dir / "einstein_isolated_qa.json"
    qa_path.write_text(json.dumps({"summary": report, "frames": show.frames}, indent=2), encoding="utf-8")
    report["qa"] = str(qa_path)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render one puppet through the approval sequence.")
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not os.environ.get("RHUBARB_PATH"):
        local = Path("/tmp/work/rb/Rhubarb-Lip-Sync-1.13.0-Linux/rhubarb")
        if local.is_file():
            os.environ["RHUBARB_PATH"] = str(local)
    report = render(args.pack, args.audio, args.out)
    print(json.dumps({key: report[key] for key in (
        "pass", "width", "height", "views", "headBouncePx", "blinkFrames",
        "swapIouMin", "swapEdgePx", "smearFrames", "smearJump", "smearBack",
        "browStainFrames", "browStainLum", "browStainHue", "browStainArea",
        "hairFringeFrames", "hairFringeCount", "hairFringeArea",
        "seamFrames", "seamStep", "blurFrames", "blurRatioMin",
        "headChangedFrames", "headChangedPx",
        "browGhostFrames", "browGhostLum", "browGhostEdge",
        "mouthJumpFrames", "mouthJumpPx",
        "alphaSpeckFrames", "alphaSpeckPx", "faceDeltaPx",
        "turnSmooth",
        "defects", "video", "contact", "qa",
    )}))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
