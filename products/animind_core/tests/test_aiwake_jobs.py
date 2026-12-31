"""Aiwake posts return a job. The debate is a second request, and tests stay offline."""
from __future__ import annotations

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


def _client(monkeypatch, tmp_path):
    monkeypatch.setenv("CORE_API_KEY", KEY)
    monkeypatch.setenv("ANIMIND_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ANIMIND_SERVERLESS", "1")
    monkeypatch.setenv("ANIMIND_JOB_STORE", "memory")
    monkeypatch.setenv("ANIMIND_FORCE_MOCK", "1")
    monkeypatch.setenv("ANIMIND_SPEND_ORIGIN", "test")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    from products.animind_core import aiwake_jobs
    from products.animind_core.app import app

    aiwake_jobs._MEMORY.clear()
    from products.animind_core.spend.guard import Frame, frame_scope

    def protect(request, body, operation, handler):
        frame = Frame(request_id="req_aiwake_job", user_ref="owner", role="user")
        with frame_scope(frame):
            return handler()

    monkeypatch.setattr("products.animind_core.app.protect", protect)
    monkeypatch.setattr("products.animind_core.aiwake_live.run_episode", lambda request, folder, deadline: None)
    return TestClient(app)


def test_aiwake_post_returns_before_the_debate(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    calls = []

    def blocked(*args, **kwargs):
        calls.append(args)
        raise AssertionError("paid provider")

    monkeypatch.setattr("httpx.post", blocked)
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
    assert done["result"]["writer"] == "fixture"
    assert done["result"]["live"] is False
    assert done["result"]["videoUrl"] is None
    assert len(done["result"]["script"]) == 6
    assert done["result"]["script"][0]["name"] == "Socrates"
    assert calls == []


def test_rap_battle_is_refused_and_a_missing_user_cannot_queue(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    monkeypatch.setattr("products.animind_core.serverless.dispatch", lambda job_id, base, path=None: "accepted")
    refused = client.post("/v1/aiwake/jobs", headers=OWN, json={**BODY, "format": "rap_battle"})
    assert refused.status_code == 400
    missing = client.post("/v1/aiwake/jobs", headers={"Authorization": f"Bearer {KEY}"}, json=BODY)
    assert missing.status_code == 404


def test_live_seat_refuses_to_call_deepseek_when_the_ledger_blocks(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "not-a-real-key")
    monkeypatch.delenv("ANIMIND_FORCE_MOCK", raising=False)
    from products.aiwake.contracts import ChatMessage
    from products.aiwake.settings import ModelSpec
    from products.animind_core.aiwake_live import SpendDeepSeek
    from products.animind_core.spend.guard import Frame, SpendDenied, frame_scope

    brain = SpendDeepSeek(
        ModelSpec(provider="deepseek", model="deepseek-flash", api_key_env="DEEPSEEK_API_KEY"),
        api_key="not-a-real-key",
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
