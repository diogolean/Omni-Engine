"""Long episodes: one plan, chapters that resume alone, one join. No network and no paid call.

Each test runs on a normal host (SQLite rows, one disk) and, when the test Postgres is up, as deployed.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import uuid
import wave
from collections import Counter

import numpy as np
import psycopg
import pytest
from fastapi.testclient import TestClient

from products.animind_core import longform, objects, owner, render, scene, serverless, soundtrack
from products.animind_core.tests.test_serverless_render import (
    KEY,
    OTHER,
    OWN,
    RUN,
    FakeBlob,
    _speak,
)
from products.animind_core.tests.test_spend_guard import URL, _limits, _postgres

ME = owner.accept_user("user_one")
CAST = [{"id": "einstein", "name": "Albert Einstein", "gender": "male"}]
SCRIPT = " ".join(
    f"Clock number {word} runs slow when it moves past me quickly. Nobody riding with clock {word} can notice any change at all."
    for word in ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
)

needs_ffmpeg = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg/ffprobe not installed",
)


@pytest.fixture(params=["disk", "serverless"])
def host(request, tmp_path, monkeypatch):
    for name in ("ANIMIND_GENERATION", "GEMINI_API_KEY", "GOOGLE_API_KEY", "DEEPSEEK_API_KEY", "OPENROUTER_API_KEY",
                 "ANIMIND_MAX_DURATION_S", "BLOB_STORE_ID", "ANIMIND_SERVERLESS", "ANIMIND_SPEND_DATABASE_URL",
                 "ANIMIND_SPEND_LEDGER"):
        monkeypatch.delenv(name, raising=False)
    for name, value in {
        "CORE_API_KEY": KEY, "CORE_PUBLIC_URL": "https://core.example", "ANIMIND_FORCE_MOCK": "1",
        "ANIMIND_PERSONAS_OFFLINE": "1", "ANIMIND_DATA_DIR": str(tmp_path / "disk0"),
    }.items():
        monkeypatch.setenv(name, value)
    schema = f"t_{uuid.uuid4().hex[:8]}"
    if request.param == "serverless":
        _postgres()
        monkeypatch.setenv("ANIMIND_SERVERLESS", "1")
        monkeypatch.setenv("ANIMIND_SPEND_DATABASE_URL", URL)
        monkeypatch.setenv("ANIMIND_SPEND_SCHEMA", schema)
        monkeypatch.setenv("BLOB_READ_WRITE_TOKEN", "not-a-real-token")
        blob = FakeBlob()
        monkeypatch.setattr(objects, "store", lambda: blob)
    monkeypatch.setattr(render, "_voice_line", _speak)
    monkeypatch.setattr(longform, "chapter_seconds", lambda: 15.0)
    from products.animind_core.app import app

    class Host(TestClient):
        kind = request.param
        disks = 0
        offers: list[int] = []

        def new_instance(self) -> None:
            if self.kind == "serverless":
                Host.disks += 1
                monkeypatch.setenv("ANIMIND_DATA_DIR", str(tmp_path / f"disk{Host.disks}"))

        def start(self, **body) -> dict:
            response = self.post("/v1/episodes", headers=OWN, json={
                "characters": CAST, "topic": "relativity", "language": "en-US", "script": SCRIPT, **body,
            })
            assert response.status_code == 200, response.text
            return response.json()

        def see(self, episode: str) -> dict:
            return self.get(f"/v1/episodes/{episode}", headers=OWN).json()

        def drain(self, episode: str) -> dict:
            """Be every worker until nothing is offered. Each part runs on a fresh instance."""
            while self.offers:
                self.new_instance()
                longform.run_part(episode, self.offers.pop(0))
            return self.see(episode)

    Host.offers = []
    Host.real_dispatch = staticmethod(longform._dispatch)
    monkeypatch.setattr(longform, "_dispatch", lambda _id, n, _base: Host.offers.append(n) or "accepted")
    yield Host(app)
    if request.param == "serverless":
        with psycopg.connect(URL) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
            conn.commit()


@pytest.fixture()
def rendered(monkeypatch):
    """A chapter render that writes a real one-second clip. ``rendered.broken`` lists chapters that fail."""
    class Log(Counter):
        broken: set[int] = set()

    log = Log()
    log.broken = set()

    def chapter(request, plan, index, owner_id, work, beat):
        log[index + 1] += 1
        beat(0.5)
        if index + 1 in log.broken:
            raise RuntimeError("the voice service hung up")
        t = np.arange(render.SAMPLE_RATE) / render.SAMPLE_RATE
        render._write_pcm(work / "voice.wav", (8000 * np.sin(2 * np.pi * 220 * t)).astype(np.int16))
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=24:duration=1",
             "-i", str(work / "voice.wav"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
             str(work / "preview.mp4")], check=True,
        )
        for name in ("preview.mp4", "voice.wav"):
            objects.push_file(work / name)
        return {"folder": work.name, "durationMs": 1000, "width": 160, "height": 90, "warnings": [], "lines": []}

    monkeypatch.setattr(longform, "render_chapter", chapter)
    return log


# ---------------------------------------------------------------- resume, cancel, owner

@needs_ffmpeg
def test_only_the_failed_chapter_is_rendered_again(host, rendered):
    rendered.broken = {2}
    episode = host.start(music="calm")
    assert episode["status"] == "queued" and episode["chapters"] == []

    failed = host.drain(episode["id"])
    count = len(failed["chapters"])
    assert count >= 3
    assert failed["status"] == "failed" and failed["error"] == "the voice service hung up"
    assert [c["status"] for c in failed["chapters"]] == ["done", "failed"] + ["done"] * (count - 2)
    assert rendered == {n: longform.TRIES if n == 2 else 1 for n in range(1, count + 1)}
    assert "result" not in failed

    rendered.broken = set()
    again = host.post(f"/v1/episodes/{episode['id']}/retry", headers=OWN).json()
    assert again["status"] == "running" and host.offers == [2]
    done = host.drain(episode["id"])
    assert done["status"] == "done" and done["progress"] == 1.0, done
    assert rendered == {n: longform.TRIES + 1 if n == 2 else 1 for n in range(1, count + 1)}
    assert done["result"]["durationMs"] == count * 1000
    assert [c["startMs"] for c in done["chapters"]] == [n * 1000 for n in range(count)]
    assert host.offers == [], "a finished episode offers no work"

    path = done["result"]["videoUrl"].removeprefix("https://core.example")
    assert host.get(path, headers=OWN).status_code == 200
    assert host.get(path, headers=OTHER).status_code == 404


def test_a_chapter_whose_worker_died_is_taken_over_and_the_old_worker_is_shut_out(host, rendered):
    episode = host.start()["id"]
    longform.run_part(episode, host.offers.pop(0))
    late = longform._Hold(episode, 1, longform._claim(episode, 1))
    assert longform._claim(episode, 1) is None, "a running chapter cannot be claimed twice"
    with longform._transaction() as run:
        run("UPDATE animind_core_episode_parts SET lease_until = 1 WHERE n = 1")
    host.offers.clear()
    seen = host.see(episode)["chapters"][0]
    assert (seen["status"], seen["error"]) == ("queued", "the worker stopped before it finished")
    assert longform._claim(episode, 1) == 2
    for write in (lambda: late.finish({}), lambda: late.fail("x"), lambda: late(0.5, {})):
        with pytest.raises(longform.Stopped):
            write()


def test_cancel_stops_the_chapters_that_are_left(host, rendered, monkeypatch):
    episode = host.start()["id"]
    longform.run_part(episode, host.offers.pop(0))
    longform.run_part(episode, host.offers.pop(0))
    before = host.see(episode)
    assert before["status"] == "running" and 0 < before["progress"] < 1

    # The cancel arrives while a chapter renders. Its next progress report ends it.
    monkeypatch.setattr(longform, "BEAT_S", 0.0)
    real = longform.render_chapter

    def interrupted(*args):
        assert host.post(f"/v1/episodes/{episode}/cancel", headers=OWN).json()["status"] == "cancelled"
        return real(*args)

    monkeypatch.setattr(longform, "render_chapter", interrupted)
    host.see(episode)
    assert longform.run_part(episode, 2) == "stopped"
    host.offers.clear()
    seen = host.see(episode)
    assert seen["status"] == "cancelled" and "result" not in seen
    assert {c["status"] for c in seen["chapters"][1:]} == {"cancelled"}
    assert host.offers == []
    assert {longform.run_part(episode, n) for n in (*range(len(seen["chapters"]) + 1), longform.JOIN_N)} == {"skipped"}
    assert host.post(f"/v1/episodes/{episode}/retry", headers=OWN).json()["status"] == "cancelled"


def test_another_user_cannot_tell_the_episode_exists(host, rendered):
    episode = host.start()["id"]
    anonymous = {"Authorization": f"Bearer {KEY}"}
    for headers in (OTHER, anonymous):
        assert host.get(f"/v1/episodes/{episode}", headers=headers).status_code == 404
        assert host.post(f"/v1/episodes/{episode}/cancel", headers=headers).status_code == 404
        assert host.post(f"/v1/episodes/{episode}/retry", headers=headers).status_code == 404
    assert host.get("/v1/episodes/000000000000", headers=OTHER).json() == {"detail": "episode not found"}
    assert host.get(f"/v1/episodes/{episode}", headers=OTHER).json() == {"detail": "episode not found"}
    assert host.see(episode)["status"] == "queued", "the stranger's cancel changed nothing"


def test_every_route_needs_the_key(host):
    user = {"X-Animind-User": "user_one"}
    for method, path in (
        ("POST", "/v1/episodes"), ("GET", "/v1/episodes/abcdefabcdef"), ("POST", "/v1/episodes/abcdefabcdef/cancel"),
        ("POST", "/v1/episodes/abcdefabcdef/retry"), ("POST", "/v1/episodes/music"),
        ("POST", "/v1/internal/jobs/abcdefabcdef/parts/0/run"),
    ):
        assert host.request(method, path, headers=user, json={}).status_code == 401, path
    assert host.post("/v1/episodes", headers={"Authorization": f"Bearer {KEY}"}, json={}).status_code == 404


# ---------------------------------------------------------------- hand-off

def test_a_serverless_host_offers_three_chapters_and_a_busy_instance_costs_no_offer(host, rendered, monkeypatch):
    episode = host.start()["id"]
    longform.run_part(episode, host.offers.pop(0))
    assert host.offers == ([1, 2, 3] if host.kind == "serverless" else [1])
    if host.kind == "disk":
        assert host.post(f"/v1/internal/jobs/{episode}/parts/1/run", headers=RUN).status_code == 404
        return
    path = f"/v1/internal/jobs/{episode}/parts/1/run"
    with render._WORKER:
        assert host.post(path, headers=RUN).status_code == 503
    monkeypatch.setattr(longform, "_dispatch", lambda *_args: "busy")
    for _ in range(serverless.MAX_DISPATCHES + 2):
        with longform._transaction() as run:
            run("UPDATE animind_core_episode_parts SET dispatched_at = 1 WHERE dispatched_at IS NOT NULL")
        host.see(episode)
    assert host.see(episode)["chapters"][0]["status"] == "queued"
    monkeypatch.setattr(longform, "_dispatch", lambda *_args: "failed")
    seen = {"status": "running"}
    for _ in range(3 * serverless.MAX_DISPATCHES + 3):  # the other chapters get their turn first
        if seen["status"] == "failed":
            break
        with longform._transaction() as run:
            run("UPDATE animind_core_episode_parts SET dispatched_at = 1 WHERE dispatched_at IS NOT NULL")
        seen = host.see(episode)
    assert (seen["status"], seen["error"]) == ("failed", "no worker accepted the work")


def test_a_part_is_handed_over_like_any_other_job(host, rendered, monkeypatch):
    """The address ``serverless.dispatch`` builds has to reach the part's own route."""
    if host.kind == "disk":
        pytest.skip("a normal host starts a thread")
    monkeypatch.setattr(longform, "_dispatch", host.real_dispatch)
    called = []

    def post(url, headers, timeout):
        called.append(url)
        return host.post(url.removeprefix("https://core.example"), headers=headers)

    monkeypatch.setattr(serverless.httpx, "post", post)
    episode = host.start()["id"]
    assert called[0] == f"https://core.example/v1/internal/jobs/{episode}/parts/0/run"
    assert host.see(episode)["status"] == "done"


# ---------------------------------------------------------------- request and spend

@pytest.mark.parametrize(("body", "detail"), [
    ({"characters": CAST * 2}, "exactly one character"), ({"template": "debate"}, "monologue"),
    ({"topic": " "}, "topic"), ({"script": None, "duration": 901}, "60 to 900"), ({"script": None, "duration": "9"}, "60 to 900"),
    ({"scenario": "moon"}, "scenario"), ({"script": "word " * 6000}, "script is over"),
    ({"script": "word " * 200}, "longer than a whole chapter"), ({"script": "We go on to it as it is so. " * 700}, "minutes to say"),
    ({"music": "abcdefabcdef"}, "music"), ({"music": "../../secret"}, "music"),
])
def test_a_request_that_cannot_work_is_refused_before_anything_runs(host, body, detail):
    response = host.post("/v1/episodes", headers=OWN, json={
        "characters": CAST, "topic": "relativity", "script": SCRIPT, **body,
    })
    assert response.status_code == 400 and detail in response.json()["detail"], response.text
    assert host.offers == []


def test_without_a_writer_or_a_script_nothing_starts(host):
    response = host.post("/v1/episodes", headers=OWN, json={"characters": CAST, "topic": "relativity", "duration": 600})
    assert (response.status_code, response.json()["detail"]) == (503, "script_writer")
    assert host.offers == []


def test_the_spend_limits_and_the_idempotency_key_of_a_render_apply(host, monkeypatch):
    if host.kind == "disk":
        pytest.skip("the ledger under test is Postgres")
    import os

    _limits(monkeypatch, os.environ["ANIMIND_SPEND_SCHEMA"], ANIMIND_SPEND_MAX_VIDEO_SEC="50")
    body = {"characters": CAST, "topic": "relativity", "script": SCRIPT}
    long = host.post("/v1/episodes", headers=OWN, json=body)
    assert (long.status_code, long.json()["detail"]) == (400, "spend:over_cap")
    asked = host.post("/v1/episodes", headers=OWN, json={**body, "script": None, "duration": 600})
    assert (asked.status_code, asked.json()["detail"]) == (400, "spend:over_cap")

    monkeypatch.setenv("ANIMIND_SPEND_MAX_VIDEO_SEC", "900")
    keyed = {**OWN, "Idempotency-Key": "episode-key-1"}
    first = host.post("/v1/episodes", headers=keyed, json=body).json()
    assert host.post("/v1/episodes", headers=keyed, json=body).json()["id"] == first["id"]
    assert host.post("/v1/episodes", headers=keyed, json={**body, "topic": "x"}).status_code == 409

    monkeypatch.setenv("ANIMIND_SPEND_DATABASE_URL", "postgresql://nobody@127.0.0.1:1/none?connect_timeout=1")
    closed = host.post("/v1/episodes", headers=OWN, json=body)
    assert (closed.status_code, closed.json()["detail"]) == (503, "spend:ledger")


@needs_ffmpeg
def test_a_music_file_belongs_to_the_user_who_sent_it(host, rendered, tmp_path):
    tone = tmp_path / "tone.wav"
    with wave.open(str(tone), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(8000)
        out.writeframes((6000 * np.sin(np.arange(16000) / 5)).astype(np.int16).tobytes())
    music = host.post("/v1/episodes/music", headers=OWN, content=tone.read_bytes()).json()["id"]
    assert host.post("/v1/episodes/music", headers=OWN, content=b"#EXTM3U\nhttp://x/y").status_code == 400
    assert host.post("/v1/episodes/music", headers=OWN, content=bytes(4_000_001)).status_code == 413
    stolen = host.post("/v1/episodes", headers=OTHER, json={
        "characters": CAST, "topic": "relativity", "script": SCRIPT, "music": music,
    })
    assert stolen.status_code == 400
    done = host.drain(host.start(music=music)["id"])
    assert done["status"] == "done", done
    assert done["result"]["music"] == music


# ---------------------------------------------------------------- the script

def test_a_script_is_split_between_sentences_only():
    text = ("Light moves at 299.792 kilometers per millisecond. Dr. Lorentz knew it. Why? Because he measured! "
            + "Every observer agrees about that one stubborn number. " * 12)
    chapters = longform.split_script(text, 20.0, 2.6)
    assert len(chapters) > 1
    assert " ".join(line for chapter in chapters for line in chapter) == " ".join(text.split())
    assert all(line[-1] in ".?!" for chapter in chapters for line in chapter)
    assert chapters[0][0].startswith("Light moves at 299.792 kilometers per millisecond.")
    assert "Dr. Lorentz knew it." in " ".join(chapters[0])
    lengths = [sum(longform._line_seconds(line, 2.6) for line in chapter) for chapter in chapters]
    assert max(lengths) <= 20 and min(lengths) > 0.5 * max(lengths)


class Writer:
    """Answers the outline and the chapter prompts. Chapter 2 misbehaves in every way the plan must fix."""

    def __init__(self, count: int) -> None:
        self.count, self.prompts, self.dead = count, [], False

    def __call__(self, prompt, *, allow_unavailable_gemini, kind, attempt=0):
        self.prompts.append(prompt)
        if "You plan one" in prompt:
            return [{"i": n, "text": f"Title {n} | Idea {n} about moving clocks and light. | What of {n}? | "
                     + ("space | close" if n == 2 else "the moon | dolly")} for n in range(1, self.count + 1)]
        if self.dead:
            return []
        wanted = [int(n) for n in prompt.split("Write only these chapters now: ")[1].split(".\n")[0].split(", ")]
        rows = [{"i": n, "text": f"Observation {n} dash {k} tells me that every moving clock is a slow clock.",
                 "emotion": "alegre"} for n in wanted for k in range(12)]
        if 2 in wanted:
            rows[:0] = [
                {"i": 2, "text": "Hello again, my friends."},
                {"i": 2, "text": "Observation 1 dash 0 tells me that every moving clock is a slow clock."},
                {"i": 2, "text": "In conclusion, time is relative. \"Clocks\" disagree and both are right."},
            ]
        return rows


def _planned(monkeypatch, tmp_path, writer, kept=None, attempt=1, keep=lambda _p, _s: None):
    monkeypatch.setenv("ANIMIND_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ANIMIND_PERSONAS_OFFLINE", "1")
    monkeypatch.setattr(render, "_voice_line", _speak)
    monkeypatch.setattr(longform.scripts, "_ask_writer", writer)
    monkeypatch.setattr(longform, "chapter_seconds", lambda: 30.0)
    request = {"character": CAST[0], "topic": "relativity", "language": "en-US", "duration": 240.0, "script": None,
               "scenario": None, "tone": "educacional", "objective": "ensinar", "voices": None}
    return longform.write_plan(request, attempt, kept or {}, keep, tmp_path)


def test_one_plan_covers_the_episode_without_a_second_hello_or_an_early_goodbye(monkeypatch, tmp_path):
    writer = Writer(8)
    plan = _planned(monkeypatch, tmp_path, writer)
    assert len(writer.prompts) == 3, "one outline, then six chapters per call"
    assert all(f"Title {n}" in writer.prompts[2] for n in range(1, 9)), "every call sees the whole plan"
    assert "Observation 6 dash" in writer.prompts[2], "and the last lines the viewer heard"

    second = [line["text"] for line in plan["chapters"][1]["lines"]]
    assert second[0] == "Clocks disagree and both are right."
    said = [line["text"] for chapter in plan["chapters"] for line in chapter["lines"]]
    assert len(said) == len(set(said)) and all(text[-1] in ".?!…" for text in said)

    beats = [line["beat"] for chapter in plan["chapters"] for line in chapter["lines"]]
    assert beats[0] == "gancho" and beats[-1] == "fechamento" and set(beats[1:-1]) == {"argumento"}
    assert (plan["chapters"][1]["scenario"], plan["chapters"][1]["camera"]) == ("space", "close")
    assert all(c["scenario"] in scene.SCENARIOS and c["camera"] in longform.CAMERAS for c in plan["chapters"])


@pytest.mark.parametrize(("sentence", "goodbye"), [
    ("I see you pass the platform.", False), ("O relógio anda até mais devagar.", False), ("See you next time.", True),
    ("Thanks for watching this.", True), ("Obrigado por assistir.", True), ("To sum up, clocks disagree.", True),
])
def test_an_ordinary_sentence_is_not_taken_for_a_goodbye(sentence, goodbye):
    assert bool(longform._FAREWELL.search(sentence)) is goodbye


def test_a_plan_that_broke_off_does_not_pay_for_its_outline_again(monkeypatch, tmp_path):
    writer, states = Writer(8), []
    writer.dead = True
    with pytest.raises(RuntimeError, match="did not deliver chapter 1"):
        _planned(monkeypatch, tmp_path, writer, keep=lambda _p, state: states.append(json.loads(json.dumps(state))))
    writer.dead, writer.prompts = False, []
    plan = _planned(monkeypatch, tmp_path, writer, kept=states[-1], attempt=2)
    assert len(plan["chapters"]) == 8
    assert not any("You plan one" in prompt for prompt in writer.prompts)
    assert all("(attempt 2)" in prompt for prompt in writer.prompts), "the ledger refuses a repeated prompt"


def test_a_voice_that_is_down_is_replaced_once_for_the_whole_episode(monkeypatch, tmp_path):
    class NoAudioReceived(Exception):
        pass

    def speak(text, pick, *args):
        if pick["voice"] == first:
            raise NoAudioReceived
        return _speak(text, pick, *args)

    first = longform.casting.cast(CAST, "en-US")[0]["voice"]
    monkeypatch.setattr(render, "_voice_line", speak)
    monkeypatch.setenv("ANIMIND_DATA_DIR", str(tmp_path))
    request = {"character": CAST[0], "topic": "relativity", "language": "en-US", "script": SCRIPT, "scenario": None,
               "voices": None}
    plan = longform.write_plan(request, 1, {}, lambda *_args: None, tmp_path)
    assert plan["voice"]["voice"] != first and "is not answering" in plan["warnings"][0]


def test_every_camera_intent_keeps_the_head_in_the_frame(monkeypatch):
    kept = []
    monkeypatch.setattr(scene.Scene, "_keep_head_in_frame", lambda self, shot, speaker: kept.append(shot.kind) or shot)
    lines = [{"text": "Time bends.", "speaker": 0, "kind": "paraphrase", "startMs": 500 + 2000 * i,
              "endMs": 2000 + 2000 * i, "view": "front"} for i in range(5)]
    zooms = {}
    for camera in longform.CAMERAS:
        film = longform._ChapterScene(
            camera=camera, card=False, template="solo", scenario="studio", rigs=[None], script=lines,
            envelope=np.zeros(1100), env_fps=100, duration_s=11.0, disclaimer="", names=["Ada"], lang="en-US",
        )
        kept.clear()
        zooms[camera] = [film.shot_for(0, i).zoom for i in range(4)]
        assert len(kept) >= 4
    assert min(zooms["close"]) > max(zooms["steady"])
    assert zooms["build"] == sorted(zooms["build"]) and zooms["build"][0] < zooms["build"][-1]
    assert zooms["wide"][0] == 1.0 and zooms["wide"][1] > 1.0


# ---------------------------------------------------------------- the real chapter render

@needs_ffmpeg
@pytest.mark.timeout(400)
def test_real_chapters_keep_one_voice_and_cut_without_a_fade(host, monkeypatch):
    if host.kind == "disk":
        pytest.skip("one real render is enough")
    voices = []

    def speak(text, pick, mp3, clip, max_s, rate=0):
        voices.append((pick["voice"], pick["pitchHz"], pick["ratePct"], max_s, rate))
        return _speak(text, pick, mp3, clip, max_s, rate)

    monkeypatch.setattr(render, "_voice_line", speak)
    monkeypatch.setattr(longform, "chapter_seconds", lambda: 4.0)
    character = host.post("/v1/characters", headers=OWN, json={
        "name": "Ada Lovelace", "source": {"kind": "prompt", "prompt": "Ada bust"},
    }).json()
    episode = host.start(characters=[character], music="calm", script=(
        "Is a moving clock slow? I say it is slow for you. Now ride with it. The clock looks perfectly normal."
    ))["id"]
    done = host.drain(episode)
    assert done["status"] == "done", done
    assert len(done["chapters"]) == 2 and len({(c["scenario"], c["camera"]) for c in done["chapters"]}) == 2
    # The first two takes only test the voice and its pace.
    assert len({voice[:3] for voice in voices}) == 1
    assert {voice[3:] for voice in voices[1:]} == {(float("inf"), 0)}, "no line is sped up"

    folder = render.settings.data_dir() / owner.job_rel(ME, episode)
    clips = [folder / c["videoUrl"].rsplit("/", 2)[1] / "preview.mp4" for c in done["chapters"]]
    assert all(objects.restore(path) for path in (*clips, folder / "episode.mp4"))
    looks = [soundtrack._look(path) for path in clips]
    for look, chapter in zip(looks, done["chapters"]):
        assert look["frames"] == round(chapter["durationMs"] / 1000 * scene.FPS)
    joined = _light(folder / "episode.mp4")
    assert len(joined) == sum(look["frames"] for look in looks)
    seam = looks[0]["frames"]
    middle = np.median(joined[seam - 30:seam - 6])
    assert joined[seam - 5:seam].min() > 0.9 * middle, "the first chapter does not fade out"
    after = np.median(joined[seam + 6:seam + 30])
    assert joined[seam:seam + 5].min() > 0.9 * after, "the second does not fade in"
    assert joined[-1] < 0.3 * middle, "the episode itself still ends in a fade"
    assert done["result"]["videoCopied"] is True


def test_a_missing_rig_fails_the_chapter(monkeypatch, tmp_path):
    monkeypatch.setattr(longform.characters, "find_skin", lambda *_args, **_kwargs: None)
    request = {
        "character": {"id": "ada", "name": "Ada"}, "language": "en-US", "format": "16:9",
        "style": "cartoon", "topic": "engines",
    }
    plan = {"voice": {}, "chapters": [{"title": "", "scenario": "studio", "camera": "steady", "lines": []}]}
    try:
        longform.render_chapter(request, plan, 0, "user_one", tmp_path, lambda *_args: None)
    except FileNotFoundError as exc:
        assert "ada" in str(exc)
    else:
        raise AssertionError("a missing rig must not render")


def _light(path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vf", "scale=32:18", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, 32 * 18).mean(axis=1)
