"""Serverless character and avatar posts return a job. The build is a second request."""
from __future__ import annotations

from fastapi.testclient import TestClient

KEY = "core-test-key"
OWN = {"Authorization": f"Bearer {KEY}", "X-Animind-User": "user_one"}
OTHER = {**OWN, "X-Animind-User": "user_two"}
RUN = {"Authorization": f"Bearer {KEY}"}


def _client(monkeypatch, tmp_path):
    monkeypatch.setenv("CORE_API_KEY", KEY)
    monkeypatch.setenv("ANIMIND_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ANIMIND_SERVERLESS", "1")
    monkeypatch.setenv("ANIMIND_JOB_STORE", "memory")
    monkeypatch.setenv("ANIMIND_FORCE_MOCK", "1")
    monkeypatch.setenv("ANIMIND_SPEND_ORIGIN", "test")
    from products.animind_core import character_jobs
    from products.animind_core.app import app

    character_jobs._MEMORY.clear()
    from products.animind_core.spend.guard import Frame, frame_scope

    def protect(request, body, operation, handler):
        frame = Frame(request_id="req_character_job", user_ref="owner", role="user")
        with frame_scope(frame):
            return handler()

    monkeypatch.setattr("products.animind_core.app.protect", protect)
    return TestClient(app)


def test_character_post_returns_before_the_build(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    built = []

    def build(body, base_url):
        built.append(body["name"])
        return {"id": "luna", "name": body["name"], "status": "ready", "views": {}}

    monkeypatch.setattr("products.animind_core.characters.create_character", build)
    sent = []
    monkeypatch.setattr(
        "products.animind_core.serverless.dispatch",
        lambda job_id, base, path=None: sent.append(job_id) or "accepted",
    )
    posted = client.post("/v1/characters", headers=OWN, json={
        "name": "Luna", "source": {"kind": "prompt", "prompt": "Luna"},
    })
    assert posted.status_code == 200, posted.text
    job = posted.json()
    assert job["status"] == "queued" and job["id"].startswith("cjob_")
    assert built == []
    assert sent == [job["id"]]
    assert client.get(f"/v1/character-jobs/{job['id']}", headers=OTHER).status_code == 404

    ran = client.post(f"/v1/internal/character-jobs/{job['id']}/run", headers=RUN)
    assert ran.status_code == 200 and ran.json()["outcome"] == "ran"
    done = client.get(f"/v1/character-jobs/{job['id']}", headers=OWN).json()
    assert done["status"] == "done" and done["result"]["name"] == "Luna"
    assert built == ["Luna"]


def test_avatar_post_returns_a_job_and_the_poll_reads_the_result(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "products.animind_core.serverless.dispatch",
        lambda job_id, base, path=None: "accepted",
    )
    monkeypatch.setattr(
        "products.animind_core.admin_avatar.run",
        lambda body, owner, base: {"id": "ada_1", "name": "Ada", "status": "ready"},
    )
    monkeypatch.setattr("products.animind_core.admin_avatar.keep", lambda owner, result: result)
    monkeypatch.setenv("ANIMIND_ADMIN_TOKEN", "admin-server-token")
    headers = {**OWN, "X-Animind-Admin": "admin-server-token", "Idempotency-Key": "avatar-key-1", "X-Request-Id": "avatar-req-1"}
    posted = client.post("/v1/avatars", headers=headers, json={
        "prompt": "Ada", "name": "Ada", "generate": True,
    })
    assert posted.status_code == 200, posted.text
    job = posted.json()
    assert job["status"] == "queued"
    pending = client.get(f"/v1/avatars/{job['id']}", headers=OWN)
    assert pending.status_code == 200 and pending.json()["status"] == "queued"
    assert client.post(f"/v1/internal/character-jobs/{job['id']}/run", headers=RUN).json()["outcome"] == "ran"
    done = client.get(f"/v1/avatars/{job['id']}", headers=OWN).json()
    assert done["id"] == "ada_1" and done["status"] == "ready"
