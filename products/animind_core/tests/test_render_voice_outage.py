"""A ready rig must not fail its render because Edge stopped serving the cast voice.

Edge drops some voices for minutes at a time: the socket closes after ``turn.start`` with
no audio, and edge-tts raises ``ConnectionClosedBeforeAudio`` once its own retries are spent.
"""
from __future__ import annotations

import types

import edge_tts
import numpy as np
import pytest
from edge_tts.exceptions import ConnectionClosedBeforeAudio, IncompleteAudio

from products.animind_core import casting, render
from products.animind_core.spend import guard
from products.animind_core.spend.guard import Frame, SpendDenied, frame_scope

JOB = "voiceoutage1"
WILLIAM = "en-AU-WilliamMultilingualNeural"
ANTONIO = "pt-BR-AntonioNeural"
FRANCISCA = "pt-BR-FranciscaNeural"
LINE = {"text": "O tempo é relativo ao observador.", "maxS": 9.0, "kind": "paraphrase", "rateAdj": 0}


def _view() -> dict:
    layer = {"name": "body", "url": "/api/library/assets/characters/x/body.png", "x": 0, "y": 0, "w": 512, "h": 640, "z": 0}
    return {"canvas": {"w": 512, "h": 640}, "layers": [layer], "visemes": {"X": layer}}


def _web_character(name: str = "Albert Einstein", char_id: str = "chr_n7NlKvR_SjdS") -> dict:
    """The full ``Character`` the web app posts for a rig in its library."""
    return {
        "id": char_id, "name": name, "status": "ready", "style": "rig", "reused": True,
        "views": {"front": _view(), "left": _view(), "right": _view()},
        "imageUrl": "/api/library/assets/characters/x/character.png", "createdAt": "2026-12-29T00:00:00Z",
    }


def _closed() -> ConnectionClosedBeforeAudio:
    return ConnectionClosedBeforeAudio(
        "The service closed the connection before sending any audio (close code 1006)",
        close_code=1006, received=("turn.start", "response"),
    )


class Studio:
    """Runs ``render._run`` up to the scene, with a scripted Edge and writer."""

    def __init__(self) -> None:
        self.dead: set[str] = set()
        self.dies_after: dict[str, int] = {}
        self.calls: list[tuple[str, str]] = []
        self.lines = [LINE | {"speaker": 0}]
        self.written = 0
        self.scene: dict | None = None
        self.frame = Frame(request_id="req_test0001", user_ref="user", role="user")

    def speak(self, voice: str, text: str) -> None:
        self.calls.append((voice, text))
        served = sum(1 for used, _text in self.calls if used == voice)
        if voice in self.dead or served > self.dies_after.get(voice, 10_000):
            raise _closed()

    def run(self, **req) -> dict:
        body = {"characters": [_web_character()], "template": "solo", "language": "pt-BR", "duration": 20} | req
        render._JOBS[JOB] = {"id": JOB, "status": "queued", "progress": 0.0, "_owner": None}
        with frame_scope(self.frame):
            render._run(JOB, body, "http://test")
        return dict(render._JOBS[JOB])


@pytest.fixture()
def studio(monkeypatch, tmp_path):
    monkeypatch.setenv("ANIMIND_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ANIMIND_FORCE_MOCK", "1")
    monkeypatch.setenv("ANIMIND_PERSONAS_OFFLINE", "1")
    monkeypatch.delenv("ANIMIND_SERVERLESS", raising=False)
    monkeypatch.delenv("ANIMIND_GENERATION", raising=False)
    # The live ledger: a free speech call is reserved and settled, and adds no usage row.
    monkeypatch.setattr(guard.ledger, "reserve", lambda *_args: "ok")
    monkeypatch.setattr(guard.ledger, "settle", lambda *_args: None)
    monkeypatch.setattr(guard.ledger, "insert_status", lambda *_args: None)
    fake = Studio()

    class Communicate:
        def __init__(self, text, voice, rate="+0%", pitch="+0Hz"):
            self.text, self.voice = text, voice

        async def save(self, path):
            fake.speak(self.voice, self.text)
            with open(path, "wb") as out:
                out.write(b"mp3")

    def write(*_args, **_kwargs):
        fake.written += 1
        return {"lines": [dict(line) for line in fake.lines], "topic": "tempo", "writer": "template"}

    def stop_at_scene(**kwargs):
        fake.scene = kwargs
        raise RuntimeError("reached the scene")

    async def no_wait(_seconds):
        return None

    monkeypatch.setattr(edge_tts, "Communicate", Communicate)
    monkeypatch.setattr(render, "asyncio", types.SimpleNamespace(run=render.asyncio.run, sleep=no_wait))
    monkeypatch.setattr(render, "_to_wav", lambda _src, dst: render._write_pcm(dst, np.full(render.SAMPLE_RATE, 4000)))
    monkeypatch.setattr(render, "line_visemes", lambda *_args: ([], "envelope"))
    monkeypatch.setattr(render.scripts, "write", write)
    monkeypatch.setattr(render.scene, "Scene", stop_at_scene)
    yield fake
    render._JOBS.pop(JOB, None)


def test_ready_rig_renders_when_the_cast_voice_is_down(studio):
    studio.dead = {WILLIAM}
    job = studio.run(voices=[{"voice": WILLIAM, "auto": True}])
    assert job["error"] == "reached the scene", job
    assert job["progress"] == 0.5
    assert studio.scene["names"] == ["Albert Einstein"]
    spoken = {voice for voice, text in studio.calls if text == LINE["text"]}
    assert spoken and WILLIAM not in spoken


def test_a_healthy_voice_is_not_replaced(studio):
    studio.run(voices=[{"voice": WILLIAM}])
    assert {voice for voice, _text in studio.calls} == {WILLIAM}


def test_render_checks_every_speaker_before_the_script_is_paid_for(studio):
    everyone = {voice for pool in casting.POOL.values() for names in pool.values() for voice in names}
    studio.dead = everyone - {ANTONIO}
    job = studio.run(
        characters=[_web_character(), _web_character("Marie Curie", "chr_b")], template="debate",
        voices=[{"voice": ANTONIO}, {"voice": FRANCISCA}],
    )
    assert studio.written == 0
    assert (job["status"], job["progress"], job["code"]) == ("failed", 0.05, "voice_unavailable")
    assert "Francisca" in job["error"] and "closed the connection" in job["error"]
    assert studio.frame.events == []


def test_a_voice_lost_mid_render_is_replaced_for_the_whole_speaker(studio):
    studio.lines = [LINE | {"speaker": 0, "text": f"Esta é a frase número {n}."} for n in range(4)]
    studio.dies_after = {WILLIAM: 3}  # the probe and two lines
    job = studio.run(voices=[{"voice": WILLIAM}])
    assert job["error"] == "reached the scene", job
    final = {text: voice for voice, text in studio.calls if text.startswith("Esta")}
    assert len(final) == 4
    assert len(set(final.values())) == 1 and WILLIAM not in final.values()


def test_render_failure_always_says_why(studio, monkeypatch):
    def denied(*_args, **_kwargs):
        raise SpendDenied("budget")

    monkeypatch.setattr(render.scripts, "write", denied)
    job = studio.run()
    assert (job["code"], job["error"]) == ("budget", "budget")

    def silent(*_args, **_kwargs):
        raise TimeoutError

    monkeypatch.setattr(render.scripts, "write", silent)
    job = studio.run()
    assert (job["code"], job["error"]) == ("render_failed", "TimeoutError")


def test_render_retries_a_truncated_take_in_the_same_voice(studio, monkeypatch):
    failures = [IncompleteAudio("truncated"), IncompleteAudio("truncated")]
    speak = studio.speak

    def flaky(voice, text):
        speak(voice, text)
        if failures:
            raise failures.pop()

    monkeypatch.setattr(studio, "speak", flaky)
    job = studio.run(voices=[{"voice": WILLIAM}])
    assert job["error"] == "reached the scene", job
    assert {voice for voice, _text in studio.calls} == {WILLIAM}


def test_render_understudy_keeps_gender_and_stays_distinct():
    einstein, bohr = casting.cast(
        [{"name": "Albert Einstein", "born": 1879}, {"name": "Niels Bohr", "born": 1885}], "pt-BR",
        [WILLIAM, "en-US-BrianMultilingualNeural"],
    )
    spare = casting.understudy(einstein, "pt-BR", {WILLIAM}, {bohr["voice"]})
    assert spare["voice"] in casting.POOL["pt-BR"]["m"]
    assert spare["voice"] not in {WILLIAM, bohr["voice"]}
    assert spare["voiceId"] == spare["voice"] and spare["label"] != einstein["label"]
    assert (spare["pitchHz"], spare["ratePct"]) == (einstein["pitchHz"], einstein["ratePct"])
    assert casting.understudy(einstein, "pt-BR", set(casting.POOL["pt-BR"]["m"]), set()) is None


def test_render_understudy_reads_a_locale_with_no_second_voice(monkeypatch):
    monkeypatch.setattr(casting, "voice_pool", lambda _lang: {"m": ["ja-JP-KeitaNeural"], "f": []})
    pick = casting.cast([{"name": "Einstein"}], "ja-JP")[0]
    spare = casting.understudy(pick, "ja-JP", {"ja-JP-KeitaNeural"}, set())
    assert "Multilingual" in spare["voice"]
