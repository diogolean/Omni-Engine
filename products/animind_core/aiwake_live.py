"""Live Aiwake debate for one Animind job.

The room is ``products.aiwake.room.DebateRoom``. The episode pass is
``products.aiwake.run_pipeline``. Both seats write with DeepSeek through the
spend ledger. A fixture brain is used only when the host forces mock or the
DeepSeek key is absent, and that path never opens a paid socket.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import httpx

from products.aiwake.contracts import RoomConstraints, SpeakerRole
from products.aiwake.models.base import LLMError, LLMProvider, LLMResponse
from products.aiwake.models.llm_factory import register_provider
from products.aiwake.room import DebateAborted, DebateRoom, Participant
from products.aiwake.settings import AiwakeSettings, MemoryConfig, ModelSpec, load_settings

from . import settings
from .llm_providers import DEEPSEEK_MODEL

WORKER_BUDGET_S = 270
TURNS = 6
_ROLES = (SpeakerRole.ORCHESTRATOR, SpeakerRole.TARGET)
_LOOSE = RoomConstraints(
    max_output_chars=280,
    max_sentences=3,
    max_words=60,
    require_single_question=False,
    banned_openers=(),
    pacing_directive="",
)


class FixtureBrain(LLMProvider):
    """Deterministic seat. Tests and mock hosts use this instead of DeepSeek."""

    registry_name = "fixture"
    requires_api_key = False

    def __init__(self) -> None:
        super().__init__(ModelSpec(provider="fixture", model="fixture", max_tokens=64, temperature=0))
        self._turn = 0

    def _dispatch(self, messages, *, max_tokens: int, temperature: float, reasoning_effort) -> LLMResponse:
        del messages, max_tokens, temperature, reasoning_effort
        self._turn += 1
        text = f"Fixture turn {self._turn}: the theme still needs a direct answer."
        return LLMResponse(text=text, model="fixture", provider="fixture", finish_reason="stop")


@register_provider
class SpendDeepSeek(LLMProvider):
    """Aiwake seat whose only paid call is the core DeepSeek writer, under the ledger."""

    registry_name = "deepseek"
    requires_api_key = True

    def _dispatch(self, messages, *, max_tokens: int, temperature: float, reasoning_effort) -> LLMResponse:
        del reasoning_effort
        key = (self._api_key or os.getenv("DEEPSEEK_API_KEY") or "").strip()
        if not key:
            raise LLMError(self.registry_name, self.spec.model, "DEEPSEEK_API_KEY is not configured")
        from .spend.guard import billable

        model = (os.getenv("DEEPSEEK_MODEL") or self.spec.model or DEEPSEEK_MODEL).strip()
        prompt = "\n".join(f"{item.role}: {item.content}" for item in messages)
        base = (os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").rstrip("/")
        body = {
            "model": model,
            "messages": [{"role": item.role, "content": item.content} for item in messages],
            "thinking": {"type": "disabled"},
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        with billable(provider="deepseek", model=model, operation="text", prompt=prompt, stream=False) as attempt:
            attempt.mark_sent()
            response = httpx.post(
                f"{base}/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=body,
                timeout=attempt.timeout(60.0),
            )
            response.raise_for_status()
            payload = response.json()
            text = str(payload["choices"][0]["message"]["content"] or "").strip()
            usage = payload.get("usage") or {}
            attempt.observe(
                input_tokens=int(usage.get("prompt_tokens") or 0),
                output_tokens=int(usage.get("completion_tokens") or 0),
                cached_tokens=usage.get("prompt_cache_hit_tokens"),
            )
        if not text:
            raise LLMError(self.registry_name, model, "empty completion")
        return LLMResponse(text=text, model=model, provider="deepseek", finish_reason="stop")


def live_writer() -> bool:
    if settings.force_mock():
        return False
    return bool((os.getenv("DEEPSEEK_API_KEY") or "").strip())


def write_script(request: dict[str, Any], deadline: float) -> dict[str, Any]:
    """Seat DebateRoom and take a short exchange. Stops before the worker budget."""
    live = live_writer()
    brains = [_brain(live), _brain(live)]
    names = [item["name"] for item in request["characters"]]
    language = "Portuguese" if request["language"] == "pt-BR" else "English"
    room = DebateRoom(AiwakeSettings(memory=MemoryConfig(persist=False)), topic=request["theme"])
    for role, name, brain in zip(_ROLES, names, brains):
        room.seat(Participant(
            role=role,
            persona_prompt=(
                f"You are {name}. Speak in {language}, in character, about the theme. "
                "Answer the other speaker. Keep each turn to two short sentences."
            ),
            provider=brain,
            display_name=name,
        ))
    room.open()
    lines: list[dict[str, Any]] = []
    battle = request["format"] == "battle"
    try:
        for index in range(TURNS):
            if time.monotonic() >= deadline:
                raise TimeoutError("aiwake worker budget")
            speaker = index % 2
            directive = _directive(request["theme"], names[speaker], names[1 - speaker], battle, index)
            utterance = room.speak(
                _ROLES[speaker],
                directive=directive,
                constraints_override=_LOOSE,
                max_attempts=1,
            )
            lines.append({
                "speaker": speaker,
                "name": names[speaker],
                "text": utterance.text,
                "beat": "abertura" if index == 0 else "fechamento" if index == TURNS - 1 else "confronto",
            })
    except DebateAborted as exc:
        raise RuntimeError("debate") from exc
    finally:
        room.close(reason="complete")
    return {
        "lines": lines,
        "writer": "deepseek" if live else "fixture",
        "live": live,
        "model": (os.getenv("DEEPSEEK_MODEL") or DEEPSEEK_MODEL).strip() if live else "fixture",
    }


def run_episode(request: dict[str, Any], output_dir: Path, deadline: float) -> Path | None:
    """Ask Aiwake for a short reel. A miss leaves the script as the episode."""
    if time.monotonic() + 20 >= deadline:
        return None
    from products.aiwake import run_pipeline

    live = live_writer()
    output_dir.mkdir(parents=True, exist_ok=True)
    result = run_pipeline(
        topic=request["theme"],
        turns=4,
        mode="fixed",
        settings=_pipeline_settings(live),
        offline=not live,
        with_audio=False,
        with_video=live and time.monotonic() + 40 < deadline,
        fresh_memory=True,
        output_dir=output_dir,
        quiet=True,
        record_script=False,
        duration_override=12.0,
    )
    video = result.video_path
    if video is None or not Path(video).is_file():
        return None
    return Path(video)


def _brain(live: bool) -> LLMProvider:
    if not live:
        return FixtureBrain()
    model = (os.getenv("DEEPSEEK_MODEL") or DEEPSEEK_MODEL).strip()
    return SpendDeepSeek(
        ModelSpec(provider="deepseek", model=model, api_key_env="DEEPSEEK_API_KEY", max_tokens=320, temperature=0.7),
        api_key=(os.getenv("DEEPSEEK_API_KEY") or "").strip(),
    )


def _pipeline_settings(live: bool) -> AiwakeSettings:
    cfg = load_settings()
    if not live:
        return cfg
    model = (os.getenv("DEEPSEEK_MODEL") or DEEPSEEK_MODEL).strip()
    spec = ModelSpec(
        provider="deepseek", model=model, api_key_env="DEEPSEEK_API_KEY", max_tokens=320, temperature=0.7,
    )
    return cfg.model_copy(update={"models": cfg.models.model_copy(update={"orchestrator": spec, "target": spec})})


def _directive(theme: str, speaker: str, other: str, battle: bool, index: int) -> str:
    if index == 0:
        return f"{speaker}, open on {theme}. Address {other}."
    if battle:
        return f"{speaker}, answer {other} on {theme}. Press the weak point. Do not change the subject."
    return f"{speaker}, answer {other} on {theme}. Define the point, then ask for the test."
