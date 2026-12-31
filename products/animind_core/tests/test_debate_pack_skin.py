"""Debate cast uses the saved Newton and Einstein packs. No image call."""
from __future__ import annotations

import json

from products.animind_core import characters


def test_library_ids_resolve_to_named_packs(tmp_path, monkeypatch):
    monkeypatch.setenv("ANIMIND_DATA_DIR", str(tmp_path))
    root = tmp_path / "assets" / "puppets"
    for pack, name in (("isaac_newton", "Isaac Newton"), ("albert_einstein", "Albert Einstein")):
        folder = root / pack
        folder.mkdir(parents=True)
        (folder / "character.json").write_text(json.dumps({"id": pack, "name": name}), encoding="utf-8")

    newton = characters.skin_for_cast({"id": "chr_NewtonLib", "name": "Isaac Newton"})
    einstein = characters.skin_for_cast({"id": "chr_EinsteinLib", "name": "Albert Einstein"})
    charge = characters.skin_for_cast({"id": "chr_ChargeLib", "name": "Einstein charge"})

    assert newton == root / "isaac_newton"
    assert einstein == root / "albert_einstein"
    assert charge is None
    assert characters.find_skin("chr_NewtonLib") is None


def test_a_quote_that_names_its_own_speaker_is_swapped():
    from products.animind_core import script

    sheet = {"quotes": [
        {"id": "q1", "text": "Newton was the greatest genius that ever existed.", "sourceKind": "primary",
         "source": "test", "url": "https://example.invalid/newton"},
        {"id": "q2", "text": "If I have seen further it is by standing on the shoulders of giants.", "sourceKind": "primary",
         "source": "test", "url": "https://example.invalid/newton"},
    ]}
    lines = [
        {"speaker": 1, "kind": "paraphrase", "text": "Then giants of gravity deserve the credit, not me."},
        {"speaker": 0, "kind": "quote", "beat": "fechamento",
         "text": "Newton was the greatest genius that ever existed.",
         "quote": {"id": "q1", "text": "Newton was the greatest genius that ever existed."}},
    ]
    changed, needs_replan = script._repair_unanswered(
        lines, ["line 1: addresses its own speaker"], "en-US", "gravity",
        ["Isaac Newton", "Albert Einstein"], allow_unavailable_gemini=False, sheets=[sheet, {"quotes": []}],
    )
    assert changed and not needs_replan
    assert "Newton" not in lines[1]["text"]
    assert lines[1]["quote"]["id"] == "q2"
