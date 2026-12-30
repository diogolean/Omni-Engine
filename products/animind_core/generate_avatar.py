"""Owner-scoped adapter to the canonical Aiwake character pipeline."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from . import objects

SCHEMA = "animind.puppet.v3"
_ID = re.compile(r"^[a-z0-9_]{1,48}$")


def generate_avatar(
    body: dict[str, Any],
    owner: str,
    base_url: str,
) -> dict[str, Any]:
    """Generate one complete layered puppet without reimplementing its factory."""
    from . import characters, rig, scene, script, serverless, settings  # noqa: PLC0415
    from .admin_avatar import image_key_present, published_rates  # noqa: PLC0415
    from .spend.guard import SpendDenied, current  # noqa: PLC0415

    name = str(body.get("name") or "person")[:40]
    prompt = str(body.get("prompt") or name)[:400]
    request_dry = body.get("dryRun") is True
    if request_dry and not settings.dry_run():
        raise SpendDenied("disabled")
    dry = request_dry and settings.dry_run()
    validated = characters.validated_puppet(base_url, name, prompt, str(body.get("rawPrompt") or "")) is not None
    paid = not validated and not rig.is_einstein(name, prompt) and not dry
    if paid:
        if not image_key_present():
            raise SpendDenied("credential")
        if not published_rates():
            raise SpendDenied("price_unavailable")
        if os.getenv("ANIMIND_AVATAR_SPEND_APPROVED") != "1":
            raise SpendDenied("approval")
        frame = current()
        limits = frame.limits if frame is not None else None
        if limits is None or limits.max_images < rig.max_image_calls():
            raise SpendDenied("over_cap")
        if limits.max_retries + 1 < rig.MAX_RETRIES:
            raise SpendDenied("over_cap")
        allowed_s = serverless.avatar_deadline_s()
        if allowed_s is not None:
            frame.image_deadline = time.monotonic() + allowed_s
    request = {
        **body,
        "name": name,
        "type": "rig",
        "source": {"kind": "prompt", "prompt": prompt},
        "reuse": body.get("reuse", False),
        "rawPrompt": body.get("rawPrompt"),
    }
    root = settings.data_dir() / "users" / owner / "puppets"
    previous_mock = os.environ.get("ANIMIND_FORCE_MOCK")
    if dry:
        os.environ["ANIMIND_FORCE_MOCK"] = "1"
    try:
        result = characters.create_character(
            request,
            base_url,
            puppets_root=root,
        )
    finally:
        if dry:
            if previous_mock is None:
                os.environ.pop("ANIMIND_FORCE_MOCK", None)
            else:
                os.environ["ANIMIND_FORCE_MOCK"] = previous_mock
    failed = list((result.get("qa") or {}).get("failed") or [])
    if result.get("generator") == "mock":
        failed.append("provider_fixture")
    # Matrix QA is offline. A validated pack is scored as filed; a new pack is repaired first.
    from .matrix.settle import after_generation, generation_failures  # noqa: PLC0415

    matrix_skin = (characters.puppets_dir() if result.get("validated") is True else root) / str(result.get("id") or "")

    matrix_report = after_generation(matrix_skin, validated=result.get("validated") is True)
    result["matrix"] = {
        "schema": None if matrix_report is None else matrix_report.get("schema"),
        "ready": bool(matrix_report and matrix_report.get("ready")),
        "failedGates": [] if matrix_report is None else (matrix_report.get("failedGates") or []),
        **({"note": matrix_report["note"]} if matrix_report and matrix_report.get("note") else {}),
    }
    # A missing report is a failure. Validated art stays ready as filed when the report says so.
    if result.get("validated") is not True:
        failed.extend(generation_failures(matrix_report))
    views = result.get("views") or {}
    # A validated pack was approved with three views and a mirrored right side.
    validated = result.get("validated") is True
    for required in ("front", "left", "right", *(() if validated else ("profile",))):
        if required not in views:
            failed.append(f"view_{required}_missing")
    if not validated and "mirror" in str((result.get("viewStatus") or {}).get("right") or "").lower():
        failed.append("view_right_reused_mirror")
    if (result.get("matte") or {}).get("warnings"):
        failed.append("matte_backdrop_not_flat")
    if result.get("frontEqualsLeft") is True:
        failed.append("view_front_reused_from_left")
    skin = (characters.puppets_dir() if validated else root) / str(result.get("id") or "")
    opaque_heads = _opaque_view_heads(skin, views)
    failed.extend(f"view_{name}_head_opaque" for name in opaque_heads)
    alignment = _alignment(views)
    failed.extend(
        f"view_{name}_alignment"
        for name, report in alignment.items()
        if not report["pass"]
    )
    result["schema"] = SCHEMA
    result["owner"] = owner
    result["status"] = "ready" if not failed else "review_required"
    result["ready"] = not failed
    result["review_required"] = bool(failed)
    result["defects"] = sorted(set(failed))
    result["scenario"] = {"embedded": False, "control": "shared", "states": ["on", "off"]}
    result["camera"] = {
        "contract": "common-canvas-per-view",
        "canvas": {
            name: view.get("canvas")
            for name, view in views.items()
            if isinstance(view, dict)
        },
        "framing": "same eye line, head scale and shoulder frame in generated-view prompts",
    }
    result["alignment"] = alignment
    result["expressions"] = {
        name: sorted((view.get("expressions") or {}).keys())
        for name, view in views.items()
        if isinstance(view, dict)
    }
    result["expressionContract"] = {
        "emotions": list(script.EMOTIONS),
        "mouth": dict(scene.EMO_MOUTH),
        "brows": {
            emotion: list(pose)
            for emotion, pose in scene.EMO_BROW_POSE.items()
        },
        "visemes": list("XABCDEFGH"),
        "lids": ["open", "half", "closed"],
        "gaze": ["center", "left", "right", "up", "down"],
        "initial": "neutro",
    }
    result["provenance"] = {
        "generator": result.get("generator"),
        "viewStatus": result.get("viewStatus"),
        "views": {
            name: {
                "status": (result.get("viewStatus") or {}).get(name),
                "resolution": view.get("canvas"),
                "reused": any(
                    word in str((result.get("viewStatus") or {}).get(name) or "").lower()
                    for word in ("mirror", "reuse", "cached")
                ),
            }
            for name, view in views.items()
            if isinstance(view, dict)
        },
        "realImage": result.get("generator") not in {"mock", "procedural"},
        "reused": bool(
            result.get("reused")
            or result.get("cached")
            or result.get("generator") == "cached-plate"
        ),
        "frontKind": result.get("frontKind"),
        "frontEqualsLeft": result.get("frontEqualsLeft"),
        "frontIsTruePhoto": result.get("frontIsTruePhoto"),
        "opaqueHeadViews": opaque_heads,
    }
    if isinstance(result.get("qa"), dict):
        result["qa"]["costUsd"] = None
    if validated:
        actual = [
            "products.animind_core.characters.validated_puppet",
            "products.animind_core.eye_control.assess_skin",
        ]
    elif result.get("generator") == "mock" or dry:
        actual = [
            "products.animind_core.characters.create_character",
            "products.animind_core.rig.build_mock_rig",
            "products.animind_core.rig.assemble",
            "products.animind_core.mouthset",
            "products.animind_core.brow_draw",
            "products.animind_core.qa.finalize",
            "products.animind_core.sheet",
            "products.animind_core.eye_control.assess_skin",
        ]
    else:
        actual = [
            "products.animind_core.characters.create_character",
            "products.animind_core.rig.build_rig",
            "products.aiwake.animator.factory.create_puppet.generate_character_image",
            "products.animind_core.rig.detect_features",
            "products.animind_core.hosted_matte.open_matte",
            "products.animind_core.rig.assemble",
            "products.animind_core.mouthset",
            "products.animind_core.brow_draw",
            "products.animind_core.qa.finalize",
            "products.animind_core.sheet",
            "products.animind_core.eye_control.assess_skin",
        ]
    result["stages"] = {
        "pipeline": "products.animind_core.characters.create_character",
        "actualModules": actual,
        "architecturalSources": list(characters.AIWAKE_AVATAR_SOURCES),
        "qa": "products.animind_core.qa.finalize",
        "eyeControl": "products.animind_core.eye_control.assess_skin",
        "dryRun": bool(dry),
    }
    result["callPlan"] = rig.call_plan()
    return result


def keep(owner: str, result: dict[str, Any]) -> dict[str, Any]:
    """Persist exactly the public POST document that GET returns."""
    character_id = str(result.get("id") or "")
    if not _ID.fullmatch(character_id):
        raise ValueError("avatar id")
    path = _root(owner) / character_id / "character.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(path)
    objects.push_character(path.parent)
    return result


def get(owner: str | None, character_id: str) -> dict[str, Any] | None:
    if owner is None or not _ID.fullmatch(character_id or ""):
        return None
    path = _root(owner) / character_id / "character.json"
    objects.restore(path)
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return found if found.get("id") == character_id else None


def _root(owner: str) -> Path:
    from . import settings  # noqa: PLC0415

    return settings.data_dir() / "users" / owner / "puppets"


def _alignment(views: dict[str, Any]) -> dict[str, Any]:
    """Geometry evidence for neck/head continuity and feature containment."""
    reports: dict[str, Any] = {}
    for view_name, view in views.items():
        if not isinstance(view, dict):
            continue
        layers = {
            str(layer.get("name")): layer
            for layer in view.get("layers") or []
            if isinstance(layer, dict)
        }
        head = _box(layers.get("head"))
        neck = _box(layers.get("neck"))
        torso = _box(layers.get("torso") or layers.get("body"))
        eyes = _box(layers.get("eyes"))
        brows = _box(layers.get("brows"))
        mouth = _box((view.get("visemes") or {}).get("X"))
        checks = {
            "torsoNeckOverlapPx2": _overlap(torso, neck),
            "neckHeadOverlapPx2": _overlap(neck, head),
            "eyesInsideHead": _center_inside(eyes, head),
            "mouthInsideHead": _center_inside(mouth, head),
            "browsInsideHead": _center_inside(brows, head),
        }
        checks["pass"] = (
            checks["torsoNeckOverlapPx2"] > 0
            and checks["neckHeadOverlapPx2"] > 0
            and checks["eyesInsideHead"]
            and checks["mouthInsideHead"]
            and checks["browsInsideHead"]
        )
        reports[view_name] = checks
    return reports


def _box(layer: Any) -> tuple[int, int, int, int] | None:
    if not isinstance(layer, dict):
        return None
    try:
        x, y, w, h = (int(layer[key]) for key in ("x", "y", "w", "h"))
    except (KeyError, TypeError, ValueError):
        return None
    return x, y, x + w, y + h


def _overlap(
    first: tuple[int, int, int, int] | None,
    second: tuple[int, int, int, int] | None,
) -> int:
    if first is None or second is None:
        return 0
    return max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0, min(first[3], second[3]) - max(first[1], second[1])
    )


def _center_inside(
    feature: tuple[int, int, int, int] | None,
    head: tuple[int, int, int, int] | None,
) -> bool:
    if feature is None or head is None:
        return False
    x = (feature[0] + feature[2]) / 2
    y = (feature[1] + feature[3]) / 2
    return head[0] <= x <= head[2] and head[1] <= y <= head[3]


def _opaque_view_heads(skin: Path, views: dict[str, Any]) -> list[str]:
    from PIL import Image  # noqa: PLC0415

    opaque: list[str] = []
    for name in views:
        path = skin / "views" / name / "head.png"
        if not path.is_file():
            continue
        with Image.open(path) as image:
            if "A" not in image.getbands() or image.getchannel("A").getextrema()[0] == 255:
                opaque.append(name)
    return opaque
