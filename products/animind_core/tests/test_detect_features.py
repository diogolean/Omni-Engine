"""The feature detector accepts the reply shapes Gemini uses, and refuses the rest. No network."""
import json
from types import SimpleNamespace

import pytest

from products.animind_core import rig
from products.animind_core.tests.test_real_avatar_path import BOXES, PAID, SIZE, _bust, client  # noqa: F401

BOXES_1000 = {
    name: [round(y0 * 1000 / SIZE[1]), round(x0 * 1000 / SIZE[0]), round(y1 * 1000 / SIZE[1]), round(x1 * 1000 / SIZE[0])]
    for name, (x0, y0, x1, y1) in BOXES.items()
}
PLAIN = json.dumps(BOXES_1000)
LABELLED = json.dumps([{"box_2d": box, "label": name.replace("_", " ")} for name, box in BOXES_1000.items()])


def _google(monkeypatch, text: str) -> list:
    calls = []

    def generate(_client, *, contents, config, kind, **_kwargs):
        calls.append((kind, config))
        if kind == "text":
            return SimpleNamespace(
                text=text, usage_metadata=SimpleNamespace(prompt_token_count=600, candidates_token_count=90),
            )
        prompt = contents if isinstance(contents, str) else contents[-1].text
        data = _bust("remove the mouth" not in prompt, len(calls))
        part = SimpleNamespace(inline_data=SimpleNamespace(data=data))
        return SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))],
            usage_metadata=SimpleNamespace(prompt_token_count=1300),
        )

    monkeypatch.delenv("ANIMIND_GENERATION", raising=False)
    monkeypatch.setattr("production.cost.google_guardrail.guarded_generate_content", generate)
    monkeypatch.setattr("production.cost.google_guardrail.make_guarded_gemini_client", lambda _key: object())
    return calls


@pytest.fixture()
def picture(tmp_path):
    path = tmp_path / "bust.png"
    path.write_bytes(_bust(True, 1))
    return path


@pytest.mark.parametrize("text", [
    PLAIN, f"[{PLAIN}]", f"```json\n{PLAIN}\n```", LABELLED, f"```json\n{LABELLED}\n```",
])
def test_every_known_reply_shape_gives_the_same_boxes(monkeypatch, picture, text):
    _google(monkeypatch, text)
    found = rig.detect_features(picture)
    assert set(found) == set(BOXES)
    for name, box in BOXES.items():
        assert all(abs(got - want) <= 1 for got, want in zip(found[name], box)), (name, found[name], box)


@pytest.mark.parametrize("text", [
    "", "I cannot find a face.", "[]", json.dumps(BOXES_1000 | {"mouth": None}),
    json.dumps(BOXES_1000 | {"mouth": [1, 2, 3]}), json.dumps({k: v for k, v in BOXES_1000.items() if k != "mouth"}),
])
def test_an_unusable_reply_is_a_value_error(monkeypatch, picture, text):
    _google(monkeypatch, text)
    with pytest.raises(ValueError):
        rig.detect_features(picture)


def test_the_request_asks_for_all_four_boxes(monkeypatch, picture):
    calls = _google(monkeypatch, PLAIN)
    rig.detect_features(picture)
    schema = calls[0][1].response_schema
    assert set(schema.required) == set(schema.properties) == set(BOXES)


@pytest.mark.timeout(300)
def test_a_new_character_survives_labelled_boxes(client, monkeypatch):  # noqa: F811
    """The production failure of 2026-12-30: avatar_build:detect_features:JSONDecodeError."""
    _google(monkeypatch, LABELLED)
    monkeypatch.setenv("ANIMIND_GENERATION", "1")
    response = client.post(
        "/v1/characters", headers=PAID, json={"name": "Luna", "source": {"kind": "prompt", "prompt": "Luna"}},
    )
    assert response.status_code == 200, response.text
    assert response.json()["generator"] == "gemini"
