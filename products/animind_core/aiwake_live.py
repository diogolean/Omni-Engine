"""Live Aiwake debate for one Animind job.

The room is ``products.aiwake.room.DebateRoom``. The episode pass is
``products.aiwake.run_pipeline``. Both seats write with DeepSeek through the
spend ledger. A missing DeepSeek key fails the job. It does not finish as a
fixture sample.
"""
from __future__ import annotations

import contextvars
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from products.aiwake import deadline as aiwake_deadline
from products.aiwake.contracts import RoomConstraints, SpeakerRole
from products.aiwake.models.base import LLMError, LLMProvider, LLMResponse
from products.aiwake.models.llm_factory import register_provider
from products.aiwake.room import DebateAborted, DebateRoom, Participant
from products.aiwake.settings import AiwakeSettings, MemoryConfig, ModelSpec, load_settings

from .llm_providers import DEEPSEEK_MODEL

HOST_BUDGET_S = 300.0
SAVE_MARGIN_S = 12.0
WORKER_BUDGET_S = HOST_BUDGET_S - SAVE_MARGIN_S
CALL_FLOOR_S = 2.0
PIPELINE_FLOOR_S = 20.0
PIPELINE_TURNS = 4
SPEECH_BUDGET_S = 8.0
REEL_S = 12.0
RENDER_OVERHEAD_S = 8.0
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


class WriterNotConfigured(RuntimeError):
    """The host has no DeepSeek key. The job must fail, not sample a fixture."""

    block = "writer_not_configured"

    def __init__(self) -> None:
        super().__init__("writer_not_configured")


class PartialScript(RuntimeError):
    """The worker budget ended after some lines were already written."""

    block = "deadline"

    def __init__(self, lines: list[dict[str, Any]], *, writer: str, live: bool, model: str) -> None:
        super().__init__("deadline")
        self.lines = lines
        self.writer = writer
        self.live = live
        self.model = model
        self.reason = "deadline"


def remaining_s(deadline: float) -> float:
    return deadline - time.monotonic()


def video_minimum_s() -> float:
    """Seconds a short reel needs: four pipeline speeches, the 12s cut, and render."""
    return PIPELINE_TURNS * SPEECH_BUDGET_S + REEL_S + RENDER_OVERHEAD_S


def live_writer() -> bool:
    return bool((os.getenv("DEEPSEEK_API_KEY") or "").strip())


def writer_name() -> str:
    return "deepseek" if live_writer() else "unconfigured"


@register_provider
class SpendDeepSeek(LLMProvider):
    """Aiwake seat whose only paid call is the core DeepSeek writer, under the ledger."""

    registry_name = "deepseek"
    requires_api_key = True

    def __init__(self, spec: ModelSpec, *, api_key: str | None = None, deadline: float | None = None) -> None:
        super().__init__(spec, api_key=api_key)
        self.deadline = deadline

    def complete(
        self,
        messages,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        reasoning_effort=None,
        max_retries: int = 3,
        backoff_s: float = 3.0,
    ) -> LLMResponse:
        del max_retries, backoff_s
        if aiwake_deadline.cancelled():
            raise LLMError(self.registry_name, self.spec.model, "aiwake worker budget")
        left = remaining_s(self.deadline) if self.deadline is not None else HOST_BUDGET_S
        if left < CALL_FLOOR_S:
            raise LLMError(self.registry_name, self.spec.model, "aiwake worker budget")
        # One attempt. A retry would spend time the worker may not have left.
        return super().complete(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            max_retries=1,
            backoff_s=0,
        )

    def _dispatch(self, messages, *, max_tokens: int, temperature: float, reasoning_effort) -> LLMResponse:
        del reasoning_effort
        key = (self._api_key or os.getenv("DEEPSEEK_API_KEY") or "").strip()
        if not key:
            raise LLMError(self.registry_name, self.spec.model, "DEEPSEEK_API_KEY is not configured")
        from .spend.guard import billable

        if aiwake_deadline.cancelled():
            raise LLMError(self.registry_name, self.spec.model, "aiwake worker budget")
        left = remaining_s(self.deadline) if self.deadline is not None else 60.0
        if left < CALL_FLOOR_S:
            raise LLMError(self.registry_name, self.spec.model, "aiwake worker budget")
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
            timeout = attempt.timeout(left)
            if aiwake_deadline.cancelled():
                raise LLMError(self.registry_name, model, "aiwake worker budget")
            response = httpx.post(
                f"{base}/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=body,
                timeout=timeout,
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


def write_script(
    request: dict[str, Any],
    deadline: float,
    on_progress: Callable[[list[dict[str, Any]]], None] | None = None,
) -> dict[str, Any]:
    """Seat DebateRoom and take a short exchange. Stops before the worker budget."""
    if not live_writer():
        raise WriterNotConfigured()
    aiwake_deadline.bind(deadline, None)
    brains = [_brain(deadline), _brain(deadline)]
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
    model = (os.getenv("DEEPSEEK_MODEL") or DEEPSEEK_MODEL).strip()
    try:
        for index in range(TURNS):
            aiwake_deadline.check()
            if remaining_s(deadline) < CALL_FLOOR_S:
                if lines:
                    raise PartialScript(lines, writer="deepseek", live=True, model=model)
                raise TimeoutError("aiwake worker budget")
            speaker = index % 2
            directive = _directive(request["theme"], names[speaker], names[1 - speaker], battle, index)
            try:
                utterance = room.speak(
                    _ROLES[speaker],
                    directive=directive,
                    constraints_override=_LOOSE,
                    max_attempts=1,
                )
            except DebateAborted as exc:
                if lines and remaining_s(deadline) < CALL_FLOOR_S:
                    raise PartialScript(lines, writer="deepseek", live=True, model=model) from exc
                raise RuntimeError("debate") from exc
            lines.append({
                "speaker": speaker,
                "name": names[speaker],
                "text": utterance.text,
                "beat": "abertura" if index == 0 else "fechamento" if index == TURNS - 1 else "confronto",
            })
            if on_progress is not None:
                on_progress(list(lines))
    finally:
        room.close(reason="complete")
    return {
        "lines": lines,
        "writer": "deepseek",
        "live": True,
        "model": model,
    }


def run_episode(
    request: dict[str, Any],
    output_dir: Path,
    deadline: float,
    on_heartbeat: Callable[[], None] | None = None,
) -> Path | None:
    """Ask Aiwake for a short reel. The factory seats receive the remaining deadline."""
    left = remaining_s(deadline)
    if left < PIPELINE_FLOOR_S:
        return None
    from products.aiwake import run_pipeline

    if not live_writer():
        raise WriterNotConfigured()
    output_dir.mkdir(parents=True, exist_ok=True)
    want_video = left >= video_minimum_s()
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["result"] = run_pipeline(
                topic=request["theme"],
                turns=PIPELINE_TURNS,
                mode="fixed",
                settings=_pipeline_settings(),
                offline=False,
                with_audio=False,
                with_video=want_video,
                fresh_memory=True,
                output_dir=output_dir,
                quiet=True,
                record_script=False,
                duration_override=min(REEL_S, left),
                timeout_s=left,
                deadline=deadline,
                video_min_s=video_minimum_s(),
            )
        except Exception as exc:  # noqa: BLE001 — the waiter turns this into a job failure
            box["error"] = exc

    cancel = threading.Event()
    aiwake_deadline.bind(deadline, cancel)
    ctx = contextvars.copy_context()
    thread = threading.Thread(target=ctx.run, args=(target,), daemon=True)
    thread.start()
    while thread.is_alive():
        left_now = remaining_s(deadline)
        if left_now <= 0:
            cancel.set()
            aiwake_deadline.abort_ffmpeg()
            thread.join(timeout=2.0)
            raise TimeoutError("aiwake pipeline budget")
        if on_heartbeat is not None:
            on_heartbeat()
        thread.join(timeout=min(5.0, max(0.1, left_now)))
    if "error" in box:
        raise box["error"]
    result = box.get("result")
    video = None if result is None else result.video_path
    if video is None or not Path(video).is_file():
        return None
    return Path(video)


def _brain(deadline: float) -> LLMProvider:
    model = (os.getenv("DEEPSEEK_MODEL") or DEEPSEEK_MODEL).strip()
    return SpendDeepSeek(
        ModelSpec(provider="deepseek", model=model, api_key_env="DEEPSEEK_API_KEY", max_tokens=320, temperature=0.7),
        api_key=(os.getenv("DEEPSEEK_API_KEY") or "").strip(),
        deadline=deadline,
    )


def _pipeline_settings() -> AiwakeSettings:
    cfg = load_settings()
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
