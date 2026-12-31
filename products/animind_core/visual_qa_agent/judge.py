"""Vision judge. Grok 4.7 first, DeepSeek Flash second. No vision means fail."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

import httpx

ITEMS = (
    "mouth_position",
    "eyebrows",
    "stable_head",
    "turn_to_camera",
    "no_floating_parts",
    "cel_shading",
)
BLOCK_BELOW = 8

PROMPT = """You are judging a cartoon puppet against the approved Einstein reference.
The sheet shows reference on the left and the sample on the right, zoomed.
Score each item from 0 to 10. Any score below 8 fails.
Items: mouth_position, eyebrows, stable_head, turn_to_camera, no_floating_parts, cel_shading.
Return JSON only:
{"scores": {"mouth_position": 0, "eyebrows": 0, "stable_head": 0, "turn_to_camera": 0, "no_floating_parts": 0, "cel_shading": 0}, "notes": "short"}
Do not approve the character. Scores only block.
"""


def _data_uri(path: Path) -> str:
    raw = path.read_bytes()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def parse_scores(payload: dict[str, Any]) -> dict[str, Any]:
    scores_in = payload.get("scores") if isinstance(payload.get("scores"), dict) else payload
    scores: dict[str, float] = {}
    missing = []
    for item in ITEMS:
        value = scores_in.get(item) if isinstance(scores_in, dict) else None
        try:
            scores[item] = float(value)
        except (TypeError, ValueError):
            missing.append(item)
    blocked = bool(missing) or any(scores.get(item, 0) < BLOCK_BELOW for item in ITEMS)
    return {
        "scores": scores,
        "missing": missing,
        "block": blocked,
        "notes": str(payload.get("notes") or ""),
        "approve": False,
    }


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.split("\n", 1)[-1]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("vision reply was not JSON")
    return json.loads(text[start:end + 1])


def _post(url: str, key: str, model: str, image: Path, provider: str) -> dict[str, Any]:
    from products.animind_core.spend.guard import billable

    body = {
        "model": model,
        "temperature": 0,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url", "image_url": {"url": _data_uri(image)}},
            ],
        }],
    }
    with billable(provider=provider, model=model, operation="visual-qa", prompt=PROMPT, images=1) as attempt:
        attempt.mark_sent()
        response = httpx.post(
            url,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=body,
            timeout=attempt.timeout(90.0),
        )
        response.raise_for_status()
        payload = response.json()
        text = payload["choices"][0]["message"]["content"]
        usage = payload.get("usage") or {}
        attempt.observe(
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
        )
    parsed = parse_scores(_extract_json(text if isinstance(text, str) else json.dumps(text)))
    parsed["model"] = model
    parsed["inputTokens"] = int(usage.get("prompt_tokens") or 0)
    parsed["outputTokens"] = int(usage.get("completion_tokens") or 0)
    return parsed


def grok_available() -> bool:
    return bool((os.getenv("XAI_API_KEY") or os.getenv("GROK_API_KEY") or "").strip())


def deepseek_available() -> bool:
    model = (os.getenv("DEEPSEEK_VISION_MODEL") or os.getenv("DEEPSEEK_MODEL") or "deepseek-flash").strip()
    return bool((os.getenv("DEEPSEEK_API_KEY") or "").strip()) and model != "deepseek-v4-pro"


def judge_sheet(image: Path) -> dict[str, Any]:
    """Score one contact sheet. Fail closed when no vision model answers."""
    errors: list[str] = []
    grok_key = (os.getenv("XAI_API_KEY") or os.getenv("GROK_API_KEY") or "").strip()
    if grok_key:
        try:
            result = _post(
                (os.getenv("XAI_BASE_URL") or "https://api.x.ai/v1").rstrip("/") + "/chat/completions",
                grok_key,
                os.getenv("GROK_VISION_MODEL") or "grok-4.7",
                image,
                "grok",
            )
            result["provider"] = "grok"
            return result
        except Exception as exc:  # noqa: BLE001 — fallback is the contract
            errors.append(f"grok: {type(exc).__name__}")
    deepseek_key = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
    model = (os.getenv("DEEPSEEK_VISION_MODEL") or "deepseek-flash").strip()
    if deepseek_key and model != "deepseek-v4-pro":
        try:
            base = (os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").rstrip("/")
            result = _post(f"{base}/chat/completions", deepseek_key, model, image, "deepseek")
            result["provider"] = "deepseek"
            result["fallbackFrom"] = errors
            return result
        except Exception as exc:  # noqa: BLE001
            errors.append(f"deepseek: {type(exc).__name__}")
    return {
        "provider": None,
        "scores": {},
        "missing": list(ITEMS),
        "block": True,
        "approve": False,
        "notes": "no vision model available; text-only approval is forbidden",
        "errors": errors,
    }
