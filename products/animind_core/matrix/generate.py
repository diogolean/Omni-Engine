"""Paid mouth and view generation for the matrix. Dry-run only counts images and cost.

The image call is the Aiwake factory path ``create_puppet.generate_character_image``,
the same reference-image entry ``one_shot_factory`` uses. A paid run stays closed until
Diogo sets ``ANIMIND_AVATAR_SPEND_APPROVED=1``. Dry-run never opens that socket.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from . import contract, gates, pack

# Published gemini-2.5-flash-image output price. Input tokens are extra and small.
IMAGE_USD = 0.039
MODEL = "gemini-2.5-flash-image"
FACTORY_CALL = "products.aiwake.animator.factory.create_puppet.generate_character_image"


def _usd(images: int) -> float:
    return round(images * IMAGE_USD, 3)


def _failed(checks: list[gates.Check], view: str, gate: str) -> bool:
    return any(check.view == view and check.gate == gate and not check.passed for check in checks)


def plan(folder: Path) -> dict[str, Any]:
    """Images this pack still needs. Scoring is local. No provider call."""
    folder = Path(folder)
    found = pack.load(folder)
    checks = gates.run(found)
    jobs: list[dict[str, Any]] = []
    for name in contract.REQUIRED_VIEWS:
        view = found.views.get(name)
        if view is None:
            jobs.append({
                "view": name, "part": "head", "images": 1,
                "why": "view missing",
                "reference": "front head and the front mouth set",
            })
            jobs.append({
                "view": name, "part": "mouth_sheet", "images": 1,
                "why": "view missing",
                "reference": "the new head and the front mouth set",
            })
            continue
        head_why = []
        if _failed(checks, name, "mouth_halo"):
            head_why.append("mouth halo")
        if _failed(checks, name, "jaw_edge"):
            head_why.append("jaw contour")
        if head_why:
            jobs.append({
                "view": name, "part": "head", "images": 1,
                "why": ", ".join(head_why),
                "reference": f"{name} head, front style",
            })
        mouth_why = []
        if _failed(checks, name, "mouth_lip") or _failed(checks, name, "mouth_style"):
            mouth_why.append("mouth drawing")
        if name in {"left", "right"} and any(check.gate == "side_mouths" and not check.passed for check in checks):
            mouth_why.append("front-derived three-quarter mouths")
        if mouth_why:
            jobs.append({
                "view": name, "part": "mouth_sheet", "images": 1,
                "why": ", ".join(dict.fromkeys(mouth_why)),
                "reference": f"{name} head and the front mouth set",
                "anchor": "nose-tip column, 37.5% of the way to the chin",
            })
        if _failed(checks, name, "body"):
            jobs.append({
                "view": name, "part": "body", "images": 1,
                "why": "provisional or missing body",
                "reference": f"{name} head",
            })
    images = sum(int(job["images"]) for job in jobs)
    return {
        "name": found.name,
        "model": MODEL,
        "factory": FACTORY_CALL,
        "images": images,
        "usd": _usd(images),
        "retryUsd": _usd(images * 2),
        "jobs": jobs,
        "gatesAfter": list(contract.GATES),
        "paid": False,
    }


def dry_run(folder: Path) -> dict[str, Any]:
    """Print the image count and the estimated cost. Does not call Gemini."""
    record = plan(folder)
    print(json.dumps(record, indent=2))
    return record


def generate(folder: Path, out: Path) -> dict[str, Any]:
    """Generate the planned sheets. Refuses unless Diogo has approved the spend."""
    if os.getenv("ANIMIND_AVATAR_SPEND_APPROVED") != "1":
        raise PermissionError("paid matrix generation waits for ANIMIND_AVATAR_SPEND_APPROVED=1")
    if Path(out).resolve() == Path(folder).resolve():
        raise ValueError("generation writes a new folder, not the source pack")
    from products.aiwake.animator.factory.create_puppet import generate_character_image

    from ..image_models import ledger_cap
    from ..spend.guard import billable

    record = plan(folder)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    drawn = []
    for job in record["jobs"]:
        destination = out / "generated" / f"{job['view']}_{job['part']}.png"
        prompt = _prompt(job)
        reference = _reference(Path(folder), job)
        edited = hashlib.sha256(reference.read_bytes()).hexdigest() if reference is not None else "none"
        with billable(
            provider="google", model=MODEL, operation="image",
            prompt=f"{prompt}\nreference-sha256:{edited}", images=1,
        ) as attempt, ledger_cap():
            attempt.mark_sent()

            def observe(usage: Any) -> None:
                attempt.observe(images=1, input_tokens=getattr(usage, "prompt_token_count", None))

            generate_character_image(
                prompt, destination, aspect_ratio="1:1", reference_path=reference,
                external_spend_guard=True, on_usage=observe,
            )
        drawn.append(str(destination))
    record["paid"] = True
    record["written"] = drawn
    record["note"] = "Sheets are raw generations. Seat each mouth on the nose-chin anchor, then run the matrix gates."
    (out / "generation.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def _prompt(job: dict[str, Any]) -> str:
    view = job["view"]
    if job["part"] == "mouth_sheet":
        mouths = ", ".join(contract.MATRIX_MOUTHS)
        return (
            f"Mouth sheet for the {view} view of this same character. "
            f"Draw {mouths} in the line, lip colour, teeth and tongue of the front mouth set. "
            "Keep the head, hair and jaw of the reference. "
            "Place each mouth on the nose-tip column, 37.5 percent of the way from the nose tip to the chin tip. "
            "No flat black mouth, no pale or green halo, no pixel stair on the lip."
        )
    if job["part"] == "body":
        return (
            f"Body for the {view} view of this same character, matching the reference head. "
            "Full torso and neck, same drawing and palette. No provisional flat stand-in."
        )
    return (
        f"Head for the {view} view of this same character, matching the reference. "
        "Clean skin around the mouth, smooth jaw contour, same line and palette as the front. "
        "No mouth painted on the head."
    )


def _reference(folder: Path, job: dict[str, Any]) -> Path | None:
    view = folder / "views" / str(job["view"]) / "head.png"
    if view.is_file():
        return view
    front = folder / "views" / "front" / "head.png"
    return front if front.is_file() else None
