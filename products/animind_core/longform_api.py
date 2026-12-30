"""Routes for long episodes. ``app`` mounts them behind the API key it uses for every route.

A caller without a user, or with someone else's episode, gets the same 404 as a
missing one, like ``/v1/render``. Work that can spend goes through ``protect``.
"""
from __future__ import annotations

import hashlib
import os
from typing import Any, Callable

from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from . import longform, owner, serverless
from .spend import ledger
from .spend.contract import publish as publish_usage
from .spend.http import http_error, protect

router = APIRouter()

# Vercel refuses a request body over 4.5 MB.
MAX_MUSIC_BYTES = 4_000_000


def _user(request: Request) -> str:
    try:
        user = owner.accept_user(request.headers.get("x-animind-user"))
    except ValueError as exc:
        raise HTTPException(400, "user") from exc
    if not user:
        raise HTTPException(404, "episode not found")
    return user


def _owned(read: Callable[[], dict[str, Any] | None]) -> dict[str, Any]:
    try:
        found = read()
    except ledger.LedgerUnavailable:
        raise http_error("ledger") from None
    if found is None:
        raise HTTPException(404, "episode not found")
    return found


@router.post("/v1/episodes")
def post_episode(body: dict, request: Request) -> dict:
    """Start a monologue of up to fifteen minutes. Poll ``GET /v1/episodes/{id}``."""
    user = _user(request)
    base = (os.getenv("CORE_PUBLIC_URL") or str(request.base_url)).rstrip("/")

    def run() -> dict:
        try:
            return longform.submit(body, user, base)
        except longform.WriterUnavailable as exc:
            raise HTTPException(503, "script_writer") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    result = protect(request, body, "longform", run)
    if result.get("replay"):  # the same Idempotency-Key: the episode it already started
        return _owned(lambda: longform.get(str(result["id"]), user))
    result["usage"] = publish_usage(result.get("usage"), job_id=str(result["id"]))
    return result


@router.get("/v1/episodes/{episode_id}")
def get_episode(episode_id: str, request: Request) -> dict:
    user = _user(request)
    return _owned(lambda: longform.get(episode_id, user))


@router.post("/v1/episodes/{episode_id}/cancel")
def cancel_episode(episode_id: str, request: Request) -> dict:
    """Stop what is left. It spends nothing, so no spend limit can keep an episode running."""
    user = _user(request)
    return _owned(lambda: longform.cancel(episode_id, user))


@router.post("/v1/episodes/{episode_id}/retry")
def retry_episode(episode_id: str, request: Request) -> dict:
    """Try the failed parts again. Finished chapters are kept."""
    user = _user(request)

    def run() -> dict:
        found = longform.retry(episode_id, user)
        if found is None:
            raise HTTPException(404, "episode not found")
        return found

    protect(request, {"retry": episode_id}, "longform", run)
    return _owned(lambda: longform.get(episode_id, user))


@router.post("/v1/episodes/music")
async def post_music(request: Request) -> dict:
    """Keep the caller's own audio file (the raw request body) as a music bed."""
    user = _user(request)
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_MUSIC_BYTES:
            raise HTTPException(413, f"music is over {MAX_MUSIC_BYTES // 1_000_000} MB")
    if not body:
        raise HTTPException(400, "send the audio file as the request body")

    def run() -> dict:
        try:
            return longform.keep_music(bytes(body), user)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    digest = {"music": hashlib.sha256(body).hexdigest()}
    result = await run_in_threadpool(protect, request, digest, "music", run)
    return {"id": result["id"]}


@router.post("/v1/internal/jobs/{episode_id}/parts/{n}/run")
def run_part(episode_id: str, n: int) -> dict:
    """The service calls this on itself. The work lives as long as this request."""
    if not serverless.enabled():
        raise HTTPException(404, "not found")
    try:
        outcome = longform.run_part(episode_id, n)
    except ledger.LedgerUnavailable:
        raise http_error("ledger") from None
    if outcome == "busy":
        raise HTTPException(503, "busy")
    return {"id": episode_id, "part": n, "outcome": outcome}
