"""Cancel token and deadline shared by an Aiwake worker and its render thread."""
from __future__ import annotations

import os
import signal
import threading
import time
from contextvars import ContextVar

_DEADLINE: ContextVar[float | None] = ContextVar("aiwake_deadline", default=None)
_CANCEL: ContextVar[threading.Event | None] = ContextVar("aiwake_cancel", default=None)


def bind(deadline: float | None, cancel: threading.Event | None) -> None:
    _DEADLINE.set(deadline)
    if cancel is not None or _CANCEL.get() is None:
        _CANCEL.set(cancel)


def remaining_s() -> float | None:
    deadline = _DEADLINE.get()
    if deadline is None:
        return None
    return deadline - time.monotonic()


def cancelled() -> bool:
    event = _CANCEL.get()
    if event is not None and event.is_set():
        return True
    left = remaining_s()
    return left is not None and left <= 0


def check() -> None:
    """Stop before the next provider call or render stage."""
    if cancelled():
        raise TimeoutError("aiwake pipeline budget")


def ffmpeg_timeout(default: float = 60.0) -> float:
    check()
    left = remaining_s()
    if left is None:
        return default
    return max(0.1, min(default, left))


def abort_ffmpeg() -> None:
    """Kill ffmpeg children of this process. Used when the worker deadline ends."""
    me = os.getpid()
    proc = "/proc"
    if not os.path.isdir(proc):
        return
    for name in os.listdir(proc):
        if not name.isdigit():
            continue
        try:
            with open(f"{proc}/{name}/stat", encoding="utf-8") as handle:
                stat = handle.read()
            with open(f"{proc}/{name}/cmdline", encoding="utf-8", errors="replace") as handle:
                cmd = handle.read()
        except OSError:
            continue
        close = stat.rfind(")")
        fields = stat[close + 2 :].split()
        if len(fields) < 2:
            continue
        if int(fields[1]) != me:
            continue
        if "ffmpeg" not in cmd:
            continue
        try:
            os.kill(int(name), signal.SIGTERM)
        except OSError:
            continue
