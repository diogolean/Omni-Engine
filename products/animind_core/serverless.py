"""Limits and job hand-off for a host that freezes between requests.

On Vercel an instance is paused once its last response is sent, its disk is
private to that instance, and one invocation lasts at most 300 s on Hobby. A
render thread started by ``POST /v1/render`` would stop there. With
``ANIMIND_SERVERLESS=1`` the job is a Postgres row (:mod:`job_rows`), the files
go to Blob (:mod:`objects`), and the render runs inside a second request to
this service, which keeps an instance awake until the MP4 is stored.
"""
from __future__ import annotations

import logging
import os

import httpx

from . import settings

_LOG = logging.getLogger("animind_core")

INVOCATION_S = 300
# A row still "running" after this belongs to an invocation the host has ended.
LEASE_S = INVOCATION_S + 30
# A queued row nobody claimed is offered again after this, while the client polls.
REDISPATCH_S = 20
MAX_DISPATCHES = 6
_ACCEPT_S = 2.0


def enabled() -> bool:
    return (os.getenv("ANIMIND_SERVERLESS") or "").strip().lower() in {"1", "true", "yes"}


def ephemeral_disk() -> bool:
    """Hosts where a local file does not outlive, or is not shared by, one instance."""
    return enabled() or any(
        os.getenv(name) for name in ("VERCEL", "AWS_LAMBDA_FUNCTION_NAME", "K_SERVICE")
    )


def _seconds(name: str, default: float | None) -> float | None:
    raw = (os.getenv(name) or "").strip()
    try:
        value = float(raw) if raw else 0.0
    except ValueError:
        value = 0.0
    return value if value > 0 else default


def max_duration_s() -> float | None:
    """Longest episode this host renders inside one invocation. ``None`` is no cap."""
    return _seconds("ANIMIND_MAX_DURATION_S", 45.0 if enabled() else None)


def avatar_deadline_s() -> float | None:
    """When to stop asking for images, so the rig can still be cut and stored in time."""
    return _seconds("ANIMIND_AVATAR_DEADLINE_S", 170.0 if enabled() else None)


def dispatch(job_id: str, base_url: str, path: str | None = None) -> str:
    """Ask this service to run a queued job in its own request.

    The answer only comes when the render ends, so a read timeout means the
    request was accepted. Anything else leaves the row queued for the next poll.
    """
    try:
        response = httpx.post(
            f"{base_url}{path or f'/v1/internal/jobs/{job_id}/run'}",
            headers={"Authorization": f"Bearer {settings.api_key()}"},
            timeout=httpx.Timeout(10.0, read=_ACCEPT_S),
        )
    except httpx.ReadTimeout:
        return "accepted"
    except httpx.HTTPError as exc:
        _LOG.warning("job %s was not dispatched: %s", job_id, type(exc).__name__)
        return "failed"
    if response.status_code == 200:
        return "accepted"
    _LOG.warning("job %s was not accepted: HTTP %d", job_id, response.status_code)
    return "busy" if response.status_code == 503 else "failed"
