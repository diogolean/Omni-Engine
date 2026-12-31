"""Aiwake posts return a job. The debate is a second request, and tests stay offline."""
from __future__ import annotations

import time

from fastapi.testclient import TestClient

KEY = "core-test-key"
OWN = {"Authorization": f"Bearer {KEY}", "X-Animind-User": "user_one"}
OTHER = {**OWN, "X-Animind-User": "user_two"}
RUN = {"Authorization": f"Bearer {KEY}"}
BODY = {
    "characters": [
        {"id": "socrates", "name": "Socrates", "kind": "catalog"},
        {"id": "newton", "name": "Isaac Newton", "kind": "catalog"},
    ],
    "theme": "whether a proof needs a witness",
    "format": "debate",
    "language": "en-US",
}
LINES = [
    {"speaker": 0, "name": "Socrates", "text": "Where does the proof start?", "beat": "abertura"},
    {"speaker": 1, "name": "Isaac Newton", "text": "With a witness.", "beat": "fechamento"},
]


def _client(monkeypatch, tmp_path, *, key: str | None = "not-a-real-key"):
    monkeypatch.setenv("CORE_API_KEY", KEY)
    monkeypatch.setenv("ANIMIND_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ANIMIND_SERVERLESS", "1")
    monkeypatch.setenv("ANIMIND_JOB_STORE", "memory")
    monkeypatch.setenv("ANIMIND_SPEND_ORIGIN", "test")
    monkeypatch.delenv("ANIMIND_FORCE_MOCK", raising=False)
    if key is None:
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    else:
        monkeypatch.setenv("DEEPSEEK_API_KEY", key)
    from products.animind_core import aiwake_jobs
    from products.animind_core.app import app

    aiwake_jobs._MEMORY.clear()
    from products.animind_core.spend.guard import Frame, frame_scope

    def protect(request, body, operation, handler):
        frame = Frame(request_id="req_aiwake_job", user_ref="owner", role="user")
        with frame_scope(frame):
            return handler()

    monkeypatch.setattr("products.animind_core.app.protect", protect)
    monkeypatch.setattr(
        "products.animind_core.aiwake_live.run_episode",
        lambda request, folder, deadline, on_heartbeat=None: None,
    )
    return TestClient(app)


def _script(request, deadline, on_progress=None):
    del request, deadline
    if on_progress is not None:
        on_progress(LINES[:1])
        on_progress(LINES)
    return {"lines": LINES, "writer": "deepseek", "live": True, "model": "deepseek-flash"}


def test_aiwake_post_returns_before_the_debate(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    calls = []

    def blocked(*args, **kwargs):
        calls.append(args)
        raise AssertionError("paid provider")

    monkeypatch.setattr("httpx.post", blocked)
    monkeypatch.setattr("products.animind_core.aiwake_live.write_script", _script)
    sent = []
    monkeypatch.setattr(
        "products.animind_core.serverless.dispatch",
        lambda job_id, base, path=None: sent.append((job_id, path)) or "accepted",
    )
    posted = client.post("/v1/aiwake/jobs", headers=OWN, json=BODY)
    assert posted.status_code == 202, posted.text
    job = posted.json()
    assert job["status"] == "queued" and job["id"].startswith("ajob_")
    assert sent == [(job["id"], f"/v1/internal/aiwake-jobs/{job['id']}/run")]
    assert client.get(f"/v1/aiwake/jobs/{job['id']}", headers=OTHER).status_code == 404

    ran = client.post(f"/v1/internal/aiwake-jobs/{job['id']}/run", headers=RUN)
    assert ran.status_code == 200 and ran.json()["outcome"] == "ran"
    done = client.get(f"/v1/aiwake/jobs/{job['id']}", headers=OWN).json()
    assert done["status"] == "done"
    assert done["result"]["writer"] == "deepseek"
    assert done["result"]["live"] is True
    assert done["result"]["videoUrl"] is None
    assert len(done["result"]["script"]) == 2
    assert done["result"]["script"][0]["name"] == "Socrates"
    assert done["cost"]["costCents"] == 0
    assert calls == []


def test_missing_deepseek_key_fails_the_job(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path, key=None)
    calls = []
    monkeypatch.setattr("httpx.post", lambda *args, **kwargs: calls.append(1))
    monkeypatch.setattr("products.animind_core.serverless.dispatch", lambda job_id, base, path=None: "accepted")
    posted = client.post("/v1/aiwake/jobs", headers=OWN, json=BODY)
    job = posted.json()
    ran = client.post(f"/v1/internal/aiwake-jobs/{job['id']}/run", headers=RUN)
    assert ran.status_code == 200
    failed = client.get(f"/v1/aiwake/jobs/{job['id']}", headers=OWN).json()
    assert failed["status"] == "failed"
    assert failed["reason"] == "writer_not_configured"
    assert failed["code"] == "writer_not_configured"
    assert failed["result"]["writer"] == "unconfigured"
    assert failed["result"]["live"] is False
    assert calls == []


def test_deadline_saves_partial_script_and_heartbeats(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    monkeypatch.setattr("products.animind_core.serverless.dispatch", lambda job_id, base, path=None: "accepted")
    seen = {}

    def partial(request, deadline, on_progress=None):
        del request, deadline
        from products.animind_core.aiwake_live import PartialScript

        if on_progress is not None:
            on_progress(LINES[:1])
        seen["mid"] = True
        raise PartialScript(LINES[:1], writer="deepseek", live=True, model="deepseek-flash")

    monkeypatch.setattr("products.animind_core.aiwake_live.write_script", partial)
    posted = client.post("/v1/aiwake/jobs", headers=OWN, json=BODY)
    job_id = posted.json()["id"]

    original = __import__("products.animind_core.aiwake_jobs", fromlist=["_save"])._save

    def watch(job):
        original(job)
        if job.get("status") == "running" and (job.get("result") or {}).get("script"):
            seen["heartbeat"] = job.get("heartbeatAt")
            seen["script"] = job["result"]["script"]

    monkeypatch.setattr("products.animind_core.aiwake_jobs._save", watch)
    ran = client.post(f"/v1/internal/aiwake-jobs/{job_id}/run", headers=RUN)
    assert ran.status_code == 200
    partial_job = client.get(f"/v1/aiwake/jobs/{job_id}", headers=OWN).json()
    assert partial_job["status"] == "partial"
    assert partial_job["reason"] == "deadline"
    assert partial_job["result"]["script"][0]["text"] == LINES[0]["text"]
    assert partial_job["result"]["writer"] == "deepseek"
    assert seen.get("heartbeat")
    assert seen.get("script")


def test_deepseek_timeout_uses_remaining_budget_and_does_not_retry(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "not-a-real-key")
    from products.aiwake.contracts import ChatMessage
    from products.aiwake.settings import ModelSpec
    from products.animind_core.aiwake_live import SpendDeepSeek

    brain = SpendDeepSeek(
        ModelSpec(provider="deepseek", model="deepseek-flash", api_key_env="DEEPSEEK_API_KEY"),
        api_key="not-a-real-key",
        deadline=time.monotonic() + 9,
    )
    seen = {"calls": 0, "timeout": None}

    class Attempt:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def mark_sent(self):
            return None

        def timeout(self, default):
            return default

        def observe(self, **kwargs):
            return None

    def boom(*args, **kwargs):
        seen["calls"] += 1
        seen["timeout"] = kwargs.get("timeout")
        raise RuntimeError("provider down")

    monkeypatch.setattr("products.animind_core.spend.guard.billable", lambda **kwargs: Attempt())
    monkeypatch.setattr("httpx.post", boom)
    try:
        brain.complete([ChatMessage(role="user", content="Say one line.")], max_retries=3, backoff_s=3)
    except Exception:
        pass
    else:
        raise AssertionError("failed provider still returned")
    assert seen["calls"] == 1
    assert seen["timeout"] is not None and seen["timeout"] <= 9


def test_job_get_reports_real_ledger_cost(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    monkeypatch.setattr("products.animind_core.aiwake_live.write_script", _script)
    monkeypatch.setattr("products.animind_core.serverless.dispatch", lambda job_id, base, path=None: "accepted")
    posted = client.post("/v1/aiwake/jobs", headers=OWN, json=BODY)
    job_id = posted.json()["id"]
    client.post(f"/v1/internal/aiwake-jobs/{job_id}/run", headers=RUN)

    def reported(job_ref):
        del job_ref
        return [
            {"status": "succeeded", "reported_micro": 15_000, "estimated_micro": 90_000, "reserved_cents": 40},
            {"status": "succeeded", "reported_micro": None, "estimated_micro": 5_000, "reserved_cents": 40},
        ]

    monkeypatch.setattr("products.animind_core.spend.ledger.rows_for_job", reported)
    done = client.get(f"/v1/aiwake/jobs/{job_id}", headers=OWN).json()
    assert done["cost"]["costCents"] == 2
    assert done["cost"]["source"] == "reported"
    assert "reservedCents" not in done["cost"]


def test_stale_heartbeat_fails_a_running_job(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    monkeypatch.setattr("products.animind_core.serverless.dispatch", lambda job_id, base, path=None: "accepted")
    posted = client.post("/v1/aiwake/jobs", headers=OWN, json=BODY)
    job_id = posted.json()["id"]
    from products.animind_core import aiwake_jobs

    row = aiwake_jobs._MEMORY[job_id]
    row["job"] = row["job"] | {
        "status": "running",
        "heartbeatAt": time.time() - 61,
        "result": {"script": LINES[:1], "writer": "deepseek", "live": True},
    }
    lost = client.get(f"/v1/aiwake/jobs/{job_id}", headers=OWN).json()
    assert lost["status"] == "failed"
    assert lost["reason"] == "worker_lost"
    assert lost["result"]["script"][0]["text"] == LINES[0]["text"]


def test_factory_passes_the_remaining_deadline_to_the_second_stage(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "not-a-real-key")
    import products.animind_core.aiwake_live  # noqa: F401 — registers SpendDeepSeek
    from products.aiwake.contracts import ChatMessage
    from products.aiwake.models.llm_factory import LLMFactory
    from products.aiwake.settings import ModelSpec

    deadline = time.monotonic() + 11
    brain = LLMFactory.build(
        ModelSpec(provider="deepseek", model="deepseek-flash", api_key_env="DEEPSEEK_API_KEY"),
        deadline=deadline,
    )
    assert getattr(brain, "deadline") == deadline
    seen = {"timeout": None}

    class Attempt:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def mark_sent(self):
            return None

        def timeout(self, default):
            return default

        def observe(self, **kwargs):
            return None

    def boom(*args, **kwargs):
        seen["timeout"] = kwargs.get("timeout")
        raise RuntimeError("provider down")

    monkeypatch.setattr("products.animind_core.spend.guard.billable", lambda **kwargs: Attempt())
    monkeypatch.setattr("httpx.post", boom)
    try:
        brain.complete([ChatMessage(role="user", content="Say one line.")])
    except Exception:
        pass
    else:
        raise AssertionError("failed provider still returned")
    assert seen["timeout"] is not None and seen["timeout"] <= 11


def test_rap_battle_is_refused_and_a_missing_user_cannot_queue(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    monkeypatch.setattr("products.animind_core.serverless.dispatch", lambda job_id, base, path=None: "accepted")
    refused = client.post("/v1/aiwake/jobs", headers=OWN, json={**BODY, "format": "rap_battle"})
    assert refused.status_code == 400
    missing = client.post("/v1/aiwake/jobs", headers={"Authorization": f"Bearer {KEY}"}, json=BODY)
    assert missing.status_code == 404


def test_live_seat_refuses_to_call_deepseek_when_the_ledger_blocks(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "not-a-real-key")
    from products.aiwake.contracts import ChatMessage
    from products.aiwake.settings import ModelSpec
    from products.animind_core.aiwake_live import SpendDeepSeek
    from products.animind_core.spend.guard import Frame, SpendDenied, frame_scope

    brain = SpendDeepSeek(
        ModelSpec(provider="deepseek", model="deepseek-flash", api_key_env="DEEPSEEK_API_KEY"),
        api_key="not-a-real-key",
        deadline=time.monotonic() + 30,
    )
    calls = []
    monkeypatch.setattr("httpx.post", lambda *args, **kwargs: calls.append(1))
    frame = Frame(request_id="req_block", user_ref="owner", role="user", block="budget")
    try:
        with frame_scope(frame):
            brain.complete([ChatMessage(role="user", content="Say one line.")], max_retries=1, backoff_s=0)
    except (SpendDenied, Exception) as exc:
        assert "budget" in str(exc) or isinstance(exc, SpendDenied) or "exhausted" in str(exc)
    else:
        raise AssertionError("blocked ledger still spoke")
    assert calls == []


def _ledger_limits(monkeypatch, tmp_path):
    from products.animind_core.tests.test_spend_guard import _limits

    _limits(monkeypatch, "public", ANIMIND_SPEND_LEDGER="sqlite")
    monkeypatch.delenv("ANIMIND_SPEND_DATABASE_URL", raising=False)
    monkeypatch.setenv("ANIMIND_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("products.animind_core.serverless.ephemeral_disk", lambda: False)


def _spend_client(monkeypatch, tmp_path, *, generation: str | None = "1"):
    client = _client(monkeypatch, tmp_path)
    _ledger_limits(monkeypatch, tmp_path)
    if generation is None:
        monkeypatch.delenv("ANIMIND_GENERATION", raising=False)
    else:
        monkeypatch.setenv("ANIMIND_GENERATION", generation)
    from products.animind_core.spend.guard import frame_scope, open_frame, user_hash

    def protect(request, body, operation, handler):
        del request, body, operation
        frame = open_frame(user_ref=user_hash("user_one"), role="user", request="req_aiwake_spend", origin="test")
        with frame_scope(frame):
            return handler()

    monkeypatch.setattr("products.animind_core.app.protect", protect)
    monkeypatch.setattr("products.animind_core.aiwake_live.write_script", _script)
    return client


def _deepseek_ok(*args, **kwargs):
    del args, kwargs

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [{"message": {"content": "A proof needs a witness before it can stand."}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "prompt_cache_hit_tokens": 0},
            }

    return Response()


def _pipeline_that_speaks(**kwargs):
    from products.aiwake.contracts import ChatMessage
    from products.aiwake.models.llm_factory import LLMFactory
    from products.aiwake.settings import ModelSpec

    brain = LLMFactory.build(
        ModelSpec(provider="deepseek", model="deepseek-flash", api_key_env="DEEPSEEK_API_KEY"),
        deadline=kwargs.get("deadline"),
    )
    brain.complete([ChatMessage(role="user", content="Say one line.")])

    class Result:
        video_path = None

    return Result()


def test_pipeline_thread_bills_the_job_user_not_the_library(monkeypatch, tmp_path):
    from products.animind_core import aiwake_live

    real_episode = aiwake_live.run_episode
    client = _spend_client(monkeypatch, tmp_path, generation="1")
    monkeypatch.setattr("products.animind_core.serverless.dispatch", lambda job_id, base, path=None: "accepted")
    monkeypatch.setattr("products.aiwake.run_pipeline", _pipeline_that_speaks)
    monkeypatch.setattr("products.animind_core.aiwake_live.run_episode", real_episode)
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return _deepseek_ok(*args, **kwargs)

    monkeypatch.setattr("httpx.post", counted)
    posted = client.post("/v1/aiwake/jobs", headers=OWN, json=BODY)
    job_id = posted.json()["id"]
    ran = client.post(f"/v1/internal/aiwake-jobs/{job_id}/run", headers=RUN)
    assert ran.status_code == 200 and ran.json()["outcome"] == "ran"
    assert calls == [1]
    from products.animind_core.spend import ledger
    from products.animind_core.spend.guard import ref_hash, user_hash

    rows = ledger.rows_for_job(ref_hash(job_id) or "")
    assert rows
    assert {row["user_id"] for row in rows} == {user_hash("user_one")}
    assert user_hash("library") not in {row["user_id"] for row in rows}
    done = client.get(f"/v1/aiwake/jobs/{job_id}", headers=OWN).json()
    assert done["status"] == "done"
    assert done["cost"]["costCents"] >= 1
    assert done["cost"]["source"] in {"reported", "estimated"}


def test_without_generation_every_thread_call_still_reserves(monkeypatch, tmp_path):
    from products.animind_core import aiwake_live

    real_episode = aiwake_live.run_episode
    client = _spend_client(monkeypatch, tmp_path, generation="1")
    monkeypatch.setattr("products.animind_core.serverless.dispatch", lambda job_id, base, path=None: "accepted")
    monkeypatch.setattr("products.aiwake.run_pipeline", _pipeline_that_speaks)
    monkeypatch.setattr("products.animind_core.aiwake_live.run_episode", real_episode)
    monkeypatch.setattr("httpx.post", _deepseek_ok)
    posted = client.post("/v1/aiwake/jobs", headers=OWN, json=BODY)
    job_id = posted.json()["id"]
    monkeypatch.delenv("ANIMIND_GENERATION", raising=False)
    ran = client.post(f"/v1/internal/aiwake-jobs/{job_id}/run", headers=RUN)
    assert ran.status_code == 200
    from products.animind_core.spend import ledger
    from products.animind_core.spend.guard import ref_hash, user_hash

    rows = ledger.rows_for_job(ref_hash(job_id) or "")
    assert rows
    assert all(row.get("reserved_cents") for row in rows)
    assert {row["user_id"] for row in rows} == {user_hash("user_one")}
    done = client.get(f"/v1/aiwake/jobs/{job_id}", headers=OWN).json()
    assert done["cost"]["costCents"] >= 1


def test_deadline_cancels_the_pipeline_before_another_llm_call(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "not-a-real-key")
    monkeypatch.setattr("products.animind_core.aiwake_live.PIPELINE_FLOOR_S", 0.0)
    monkeypatch.setattr("products.animind_core.aiwake_live.video_minimum_s", lambda: 10_000.0)
    calls = []
    monkeypatch.setattr("httpx.post", lambda *args, **kwargs: calls.append(1))

    def late_pipeline(**kwargs):
        import time as clock

        from products.aiwake.contracts import ChatMessage
        from products.aiwake.deadline import cancelled
        from products.aiwake.models.llm_factory import LLMFactory
        from products.aiwake.settings import ModelSpec

        end = clock.monotonic() + 4
        while clock.monotonic() < end and not cancelled():
            clock.sleep(0.02)
        if cancelled():
            class Stopped:
                video_path = None

            return Stopped()
        brain = LLMFactory.build(
            ModelSpec(provider="deepseek", model="deepseek-flash", api_key_env="DEEPSEEK_API_KEY"),
            deadline=kwargs.get("deadline"),
        )
        brain.complete([ChatMessage(role="user", content="Say one line.")])
        class Late:
            video_path = None

        return Late()

    monkeypatch.setattr("products.aiwake.run_pipeline", late_pipeline)
    from products.animind_core.aiwake_live import run_episode

    try:
        run_episode(BODY, tmp_path / "episode", time.monotonic() + 0.25)
    except TimeoutError:
        pass
    else:
        raise AssertionError("deadline did not stop the episode")
    time.sleep(0.4)
    assert calls == []


def test_a_long_first_speech_keeps_the_heartbeat_fresh(monkeypatch, tmp_path):
    import threading

    client = _client(monkeypatch, tmp_path)
    monkeypatch.setattr("products.animind_core.serverless.dispatch", lambda job_id, base, path=None: "accepted")
    from products.animind_core import aiwake_jobs

    clock = {"t": 1_700_000_000.0}
    monkeypatch.setattr("products.animind_core.aiwake_jobs.time.time", lambda: clock["t"])
    monkeypatch.setattr(aiwake_jobs, "HEARTBEAT_EVERY_S", 0.05)
    entered = threading.Event()
    release = threading.Event()

    def blocked(*args, **kwargs):
        entered.set()
        release.wait(8)
        return _deepseek_ok(*args, **kwargs)

    monkeypatch.setattr("httpx.post", blocked)

    from contextlib import contextmanager

    @contextmanager
    def free_call(**kwargs):
        del kwargs

        class Attempt:
            def mark_sent(self):
                return None

            def timeout(self, default):
                return default

            def observe(self, **obs):
                del obs

        yield Attempt()

    monkeypatch.setattr("products.animind_core.spend.guard.billable", free_call)
    posted = client.post("/v1/aiwake/jobs", headers=OWN, json=BODY)
    job_id = posted.json()["id"]
    worker = threading.Thread(target=aiwake_jobs.run, args=(job_id,), daemon=True)
    worker.start()
    assert entered.wait(5)
    first = aiwake_jobs._MEMORY[job_id]["job"].get("heartbeatAt")
    assert first
    clock["t"] += 90
    deadline = time.time() + 2
    while time.time() < deadline:
        beat = aiwake_jobs._MEMORY[job_id]["job"].get("heartbeatAt")
        if beat and beat >= clock["t"]:
            break
        time.sleep(0.02)
    else:
        release.set()
        worker.join(2)
        raise AssertionError("heartbeat did not move during the long speech")
    live = client.get(f"/v1/aiwake/jobs/{job_id}", headers=OWN).json()
    assert live["status"] == "running"
    assert live.get("reason") != "worker_lost"
    release.set()
    worker.join(8)
    assert not worker.is_alive()
