"""Known Aiwake puppets and arenas. Assets live on Drive, not in this repository."""
from __future__ import annotations

from typing import Any

# Canonical library: Google Drive factory folder, mounted as {ASSETS_PATH}/puppets/.
DRIVE_FACTORY = "1oY2PhpDbZdBfkj0sxi63UUuoj3uapnR3"
DRIVE_PUPPETS = "1BZB1wXUiTkXLqVUBygAT6r3S1c99PC3F"

PUPPETS: tuple[dict[str, Any], ...] = (
    {
        "id": "deepseek_cyborg_v3",
        "name": "DEEPSEEK",
        "role": "production",
        "layout": "views",
        "views": ("front", "left", "right"),
        "mouths": "mouths/deepseek_production/{front,facing_left,facing_right}",
        "eyes": "eyelid_half / eyelid_blink per view; no iris tracking",
        "brows": "procedural ink; no PNG",
        "importable": True,
    },
    {
        "id": "claude_cyborg_v1",
        "name": "CLAUDE",
        "role": "production",
        "layout": "views",
        "views": ("front", "left", "right"),
        "mouths": "mouths/v14_master_signoff/{front,facing_left,facing_right}",
        "eyes": "eyelid_v14_half / eyelid_v14_blink per view; no iris tracking",
        "brows": "eyebrows/eyebrow_left.png and eyebrow_right.png",
        "importable": True,
    },
    {
        "id": "chatgpt_cyborg_v1",
        "name": "CHATGPT",
        "role": "production",
        "layout": "views",
        "views": ("front", "left", "right"),
        "mouths": "mouths/v14_master_signoff/{front,facing_left,facing_right}",
        "eyes": "eyelid_v14 per view; no iris tracking",
        "brows": "PNG if present, else procedural",
        "importable": True,
    },
    {
        "id": "gemini_cyborg_v2",
        "name": "GEMINI",
        "role": "production",
        "layout": "flat",
        "views": ("right",),
        "mouths": "mouths/mouth_{A-H,X}.png plus rest mouths",
        "eyes": "eyes_half / eyes_blink on the flat canvas",
        "brows": "PNG if present",
        "importable": True,
    },
    {
        "id": "llama_cyborg_v2",
        "name": "LLAMA",
        "role": "production",
        "layout": "flat",
        "views": ("left",),
        "mouths": "mouths/mouth_{A-H,X}.png plus rest mouths",
        "eyes": "eyes_half / eyes_blink on the flat canvas",
        "brows": "PNG if present",
        "importable": True,
    },
    {
        "id": "gemini_robot",
        "name": "GEMINI (legacy)",
        "role": "legacy",
        "layout": "flat",
        "views": (),
        "mouths": "older skin",
        "eyes": "older skin",
        "brows": "older skin",
        "importable": False,
    },
    {
        "id": "gemini_robot_v1",
        "name": "GEMINI v1 (legacy)",
        "role": "legacy",
        "layout": "flat",
        "views": (),
        "mouths": "older skin",
        "eyes": "older skin",
        "brows": "older skin",
        "importable": False,
    },
    {
        "id": "llama_robot",
        "name": "LLAMA (legacy)",
        "role": "legacy",
        "layout": "flat",
        "views": (),
        "mouths": "older skin",
        "eyes": "older skin",
        "brows": "older skin",
        "importable": False,
    },
    {
        "id": "llama_robot_v1",
        "name": "LLAMA v1 (legacy)",
        "role": "legacy",
        "layout": "flat",
        "views": (),
        "mouths": "older skin",
        "eyes": "older skin",
        "brows": "older skin",
        "importable": False,
    },
)

BACKGROUNDS: tuple[dict[str, str], ...] = (
    {"id": "aiwake_arena_panorama_v2", "file": "aiwake_arena_panorama_v2.png", "title": "Library"},
    {"id": "aiwake_arena_panorama_v3", "file": "aiwake_arena_panorama_v3.png", "title": "Royal Observatory"},
    {"id": "arena_04_clockwork_foundry", "file": "arena_04_clockwork_foundry.png", "title": "Clockwork Foundry"},
    {"id": "arena_05_botanical_conservatory", "file": "arena_05_botanical_conservatory.png", "title": "Botanical Conservatory"},
    {"id": "arena_06_royal_circular_vault", "file": "arena_06_royal_circular_vault.png", "title": "Royal Circular Vault"},
    {"id": "arena_07_council_chamber", "file": "arena_07_council_chamber.png", "title": "Council Chamber"},
    {"id": "arena_08_subterranean_relay", "file": "arena_08_subterranean_relay.png", "title": "Subterranean Relay"},
    {"id": "arena_09_sky_armory_hangar", "file": "arena_09_sky_armory_hangar.png", "title": "Sky Armory Hangar"},
    {"id": "arena_10_celestial_cartography", "file": "arena_10_celestial_cartography.png", "title": "Celestial Cartography"},
    {"id": "arena_11_alchemical_apothecary", "file": "arena_11_alchemical_apothecary.png", "title": "Alchemical Apothecary"},
    {"id": "arena_12_clock_tower_interior", "file": "arena_12_clock_tower_interior.png", "title": "Clock Tower Interior"},
    {"id": "arena_13_grand_greenhouse_atrium", "file": "arena_13_grand_greenhouse_atrium.png", "title": "Grand Greenhouse Atrium"},
    {"id": "arena_14_telegraphic_exchange", "file": "arena_14_telegraphic_exchange.png", "title": "Telegraphic Exchange"},
    {"id": "arena_15_chamber_of_reason", "file": "arena_15_chamber_of_reason.png", "title": "Chamber of Reason"},
)


def puppet(aiwake_id: str) -> dict[str, Any] | None:
    for row in PUPPETS:
        if row["id"] == aiwake_id:
            return row
    return None
