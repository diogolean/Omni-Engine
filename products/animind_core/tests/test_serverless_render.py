"""Render on a host that freezes between requests: shared rows, Blob files, one worker request."""
from __future__ import annotations

import io
import shutil
import subprocess
import tarfile
import uuid

import numpy as np
import psycopg
import pytest
from fastapi.testclient import TestClient

from products.animind_core import job_rows, objects, owner, render, serverless
from products.animind_core.tests.test_spend_guard import URL, _postgres

KEY = "core-test-key"
OWN = {"Authorization": f"Bearer {KEY}", "X-Animind-User": "user_one"}
OTHER = {**OWN, "X-Animind-User": "user_two"}
RUN = {"Authorization": f"Bearer {KEY}"}


class FakeBlob:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}

    def put(self, name: str, body: bytes, content_type: str) -> None:
        self.files[name] = body

    def get(self, name: str) -> bytes | None:
        return self.files.get(name)


@pytest.fixture()
def blob(monkeypatch):
    fake = FakeBlob()
    monkeypatch.setattr(objects, "store", lambda: fake)
    return fake


@pytest.fixture()
def host(tmp_path, monkeypatch, blob):
    """The app as deployed. ``host.new_instance()`` starts an instance with an empty disk."""
    _postgres()
    schema = f"t_{uuid.uuid4().hex[:8]}"
    for name in ("ANIMIND_GENERATION", "GEMINI_API_KEY", "GOOGLE_API_KEY", "DEEPSEEK_API_KEY",
                 "ANIMIND_MAX_DURATION_S", "BLOB_STORE_ID"):
        monkeypatch.delenv(name, raising=False)
    for name, value in {
        "CORE_API_KEY": KEY, "CORE_PUBLIC_URL": "https://core.example", "ANIMIND_SERVERLESS": "1",
        "ANIMIND_SPEND_DATABASE_URL": URL, "ANIMIND_SPEND_SCHEMA": schema, "ANIMIND_FORCE_MOCK": "1",
        "ANIMIND_PERSONAS_OFFLINE": "1", "BLOB_READ_WRITE_TOKEN": "not-a-real-token",
    }.items():
        monkeypatch.setenv(name, value)
    from products.animind_core.app import app

    class Host(TestClient):
        disks = 0

        def new_instance(self) -> None:
            Host.disks += 1
            monkeypatch.setenv("ANIMIND_DATA_DIR", str(tmp_path / f"disk{Host.disks}"))
            render._JOBS.clear()

        def sql(self, statement: str) -> None:
            with psycopg.connect(URL) as conn:
                conn.execute(f"SET search_path TO {schema}")
                conn.execute(statement)
                conn.commit()

    client = Host(app)
    client.new_instance()
    yield client
    with psycopg.connect(URL) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        conn.commit()


@pytest.fixture()
def offers(monkeypatch):
    sent: list[tuple[str, str]] = []
    monkeypatch.setattr(serverless, "dispatch", lambda job_id, base: sent.append((job_id, base)) or "accepted")
    monkeypatch.setattr(render.shutil, "which", lambda name: f"/usr/bin/{name}")
    return sent


def _submit(host, **body) -> dict:
    response = host.post("/v1/render", headers=OWN, json={
        "characters": [{"id": "c1", "name": "Ada"}], "template": "solo", "topic": "time", **body,
    })
    assert response.status_code == 200, response.text
    return response.json()


def test_a_job_is_a_shared_row_and_only_its_owner_sees_it(host, offers):
    job = _submit(host)
    assert job["status"] == "queued"
    assert offers == [(job["id"], "https://core.example")]
    host.new_instance()
    assert host.get(f"/v1/jobs/{job['id']}", headers=OWN).json()["status"] == "queued"
    assert host.get(f"/v1/jobs/{job['id']}", headers=OTHER).status_code == 404
    assert offers == [(job["id"], "https://core.example")], "a poll right after must not offer it twice"


def test_a_lost_offer_is_repeated_and_then_given_up(host, offers):
    job = _submit(host)
    for _ in range(serverless.MAX_DISPATCHES + 2):
        host.sql("UPDATE animind_core_jobs SET dispatched_at = now() - interval '1 minute'")
        seen = host.get(f"/v1/jobs/{job['id']}", headers=OWN).json()
    assert len(offers) == serverless.MAX_DISPATCHES
    assert (seen["status"], seen["error"]) == ("failed", "no worker accepted the render")


def test_a_job_runs_once_and_a_killed_worker_is_reported(host, offers, monkeypatch):
    runs = []
    monkeypatch.setattr(render, "_run", lambda job_id, req, base: runs.append(job_id))  # dies without a result
    job = _submit(host)
    path = f"/v1/internal/jobs/{job['id']}/run"
    assert host.post(path).status_code == 401
    assert host.post(path, headers=RUN).json()["outcome"] == "ran"
    assert host.post(path, headers=RUN).json()["outcome"] == "skipped"
    assert runs == [job["id"]]
    host.sql("UPDATE animind_core_jobs SET lease_until = now() - interval '1 second'")
    seen = host.get(f"/v1/jobs/{job['id']}", headers=OWN).json()
    assert (seen["status"], seen["error"]) == ("failed", "render exceeded the host time limit")


def test_a_busy_instance_leaves_the_job_queued(host, offers):
    job = _submit(host)
    with render._WORKER:
        assert host.post(f"/v1/internal/jobs/{job['id']}/run", headers=RUN).status_code == 503
    assert host.get(f"/v1/jobs/{job['id']}", headers=OWN).json()["status"] == "queued"


def test_an_unreachable_database_is_a_503(host, offers, monkeypatch):
    monkeypatch.setenv("ANIMIND_SPEND_DATABASE_URL", "postgresql://nobody@127.0.0.1:1/none?connect_timeout=1")
    response = host.post("/v1/render", headers=OWN, json={"characters": [{"id": "c1", "name": "Ada"}]})
    assert (response.status_code, response.json()["detail"]) == (503, "spend:ledger")
    assert offers == []


def test_the_worker_route_does_not_exist_on_a_normal_host(host, monkeypatch):
    monkeypatch.delenv("ANIMIND_SERVERLESS")
    assert host.post("/v1/internal/jobs/abc12345/run", headers=RUN).status_code == 404


def test_health_describes_the_host(host):
    body = host.get("/v1/health").json()
    assert (body["mode"], body["ledger"], body["storage"]) == ("mock", "postgres", "blob")
    assert body["render"]["maxDurationS"] == 45


@pytest.mark.parametrize(("error", "status", "outcome"), [
    ("ReadTimeout", None, "accepted"), ("ConnectError", None, "failed"),
    (None, 200, "accepted"), (None, 503, "busy"), (None, 401, "failed"),
])
def test_dispatch_reads_a_timeout_as_accepted(monkeypatch, error, status, outcome):
    monkeypatch.setenv("CORE_API_KEY", KEY)
    seen = {}

    def post(url, headers, timeout):
        seen.update(url=url, headers=headers)
        if error:
            raise getattr(serverless.httpx, error)("x")
        return serverless.httpx.Response(status)

    monkeypatch.setattr(serverless.httpx, "post", post)
    assert serverless.dispatch("abc12345", "https://core.example") == outcome
    assert seen["url"] == "https://core.example/v1/internal/jobs/abc12345/run"
    assert seen["headers"] == {"Authorization": f"Bearer {KEY}"}


def _character(host, name: str, prompt: str) -> dict:
    posted = host.post("/v1/characters", headers=OWN, json={
        "name": name, "source": {"kind": "prompt", "prompt": prompt},
    })
    assert posted.status_code == 200, posted.text
    job = posted.json()
    assert job["status"] == "queued"
    ran = host.post(f"/v1/internal/character-jobs/{job['id']}/run", headers=RUN)
    assert ran.status_code == 200 and ran.json()["outcome"] == "ran"
    done = host.get(f"/v1/character-jobs/{job['id']}", headers=OWN).json()
    assert done["status"] == "done", done.get("error")
    return done["result"]


def test_another_instance_serves_a_character_but_not_to_another_user(host, blob, tmp_path, monkeypatch):
    monkeypatch.setattr(serverless, "dispatch", lambda job_id, base, path=None: "accepted")
    made = _character(host, "Ada", "Ada bust")
    assert len(blob.files) == 1, "a character is one upload"
    host.new_instance()
    layer = made["views"]["front"]["layers"][0]["url"].split("/v1/files/", 1)[1]
    assert host.get(f"/v1/files/{layer}").status_code == 200

    mine = owner.accept_user("user_one")
    blob.files[f"animind-core/files/users/{mine}/jobs/jobowner0001/voice.wav"] = b"RIFF"
    path = f"/v1/files/users/{mine}/jobs/jobowner0001/voice.wav"
    assert host.get(path, headers=OTHER).status_code == 404
    assert not list(tmp_path.rglob("voice.wav"))
    assert host.get(path, headers=OWN).content == b"RIFF"


def test_an_archive_cannot_write_outside_its_character(host, blob, tmp_path):
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w") as archive:
        info = tarfile.TarInfo("../../escaped.json")
        info.size = 2
        archive.addfile(info, io.BytesIO(b"{}"))
    blob.files["animind-core/assets/puppets/ada_1.tar"] = payload.getvalue()
    with pytest.raises(tarfile.OutsideDestinationError):
        render.characters.find_skin("ada_1")
    assert not list(tmp_path.rglob("escaped.json"))


def test_a_large_video_is_streamed_or_sent_in_small_ranges(host):
    mine = owner.accept_user("user_one")
    video = render._job_dir(mine, "jobowner0002") / "preview.mp4"
    video.parent.mkdir(parents=True)
    data = np.random.default_rng(0).bytes(5_000_000)
    video.write_bytes(data)
    url = f"/v1/files/users/{mine}/jobs/jobowner0002/preview.mp4"
    whole = host.get(url, headers=OWN)
    assert whole.content == data and "content-length" not in whole.headers
    first = host.get(url, headers={**OWN, "Range": "bytes=0-"})
    assert first.status_code == 206 and first.content == data[:4_000_000]
    assert first.headers["content-range"] == "bytes 0-3999999/5000000"
    rest = host.get(url, headers={**OWN, "Range": "bytes=4000000-"})
    assert first.content + rest.content == data
    assert host.get(url, headers={**OWN, "Range": "bytes=5000000-"}).status_code == 416


def _speak(text: str, _pick, mp3, clip, _max_s, _rate=0):
    seconds = max(0.8, 0.22 * len(text.split()))
    t = np.arange(int(seconds * render.SAMPLE_RATE)) / render.SAMPLE_RATE
    pcm = (9000 * np.sin(2 * np.pi * 180 * t) * (0.55 + 0.45 * np.sin(2 * np.pi * 3 * t))).astype(np.int16)
    render._write_pcm(clip, pcm)
    return pcm, "+0%"


@pytest.mark.timeout(400)
@pytest.mark.parametrize("template", ["solo", "debate"])
def test_an_episode_is_rendered_by_one_instance_and_watched_from_another(host, monkeypatch, template):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg/ffprobe not installed")
    monkeypatch.setattr(render, "_voice_line", _speak)
    monkeypatch.setattr(serverless, "dispatch", lambda job_id, base, path=None: "failed")
    monkeypatch.setenv("ANIMIND_MAX_DURATION_S", "12")
    names = ["Ada Lovelace", "Alan Turing"][: 2 if template == "debate" else 1]
    cast = [_character(host, name, f"{name} bust") for name in names]
    host.new_instance()
    job = _submit(host, characters=cast, template=template, language="en-US", duration=90)

    host.new_instance()
    assert host.post(f"/v1/internal/jobs/{job['id']}/run", headers=RUN).json()["outcome"] == "ran"

    host.new_instance()
    done = host.get(f"/v1/jobs/{job['id']}", headers=OWN).json()
    assert done["status"] == "done", done.get("error")
    result = done["result"]
    assert result["rigged"] == [True] * len(names)
    assert "duration limited to 12s on this host (90s requested)" in result["warnings"]
    views = {(line["speaker"], line["view"]) for line in result["script"]}
    if template == "solo":
        assert {(0, "front"), (0, "right")} <= views
    else:
        assert {speaker for speaker, _view in views} == {0, 1}
    assert result["videoUrl"].startswith("https://core.example/v1/files/users/")
    path = result["videoUrl"].removeprefix("https://core.example")
    assert host.get(path, headers=OTHER).status_code == 404
    video = host.get(path, headers=OWN)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name", "-of", "csv=p=0", "-"],
        input=video.content, capture_output=True, check=True,
    ).stdout.decode()
    assert "h264" in probe and "aac" in probe


def test_two_claims_cannot_both_win(host, offers):
    job = _submit(host)
    assert job_rows.claim(job["id"]) is not None
    assert job_rows.claim(job["id"]) is None
