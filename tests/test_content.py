import pytest

from dnd_ai.content.convert import (
    attack_summary,
    local_key,
    monster_row,
    parse_dice,
    spell_row,
    weapon_row,
)
from dnd_ai.content.db import add_pack, add_rows, connect, find_by_name

# Trimmed copies of real Open5e records (only the fields the converters read)
SCIMITAR_ATTACK = {
    "name": "Scimitar attack", "to_hit_mod": 4, "reach": 5, "range": None,
    "damage_die_count": 1, "damage_die_type": "D6", "damage_bonus": 2,
    "damage_type": {"name": "Slashing", "key": "slashing"},
}
GOBLIN_WARRIOR = {
    "key": "srd-2024_goblin-warrior", "name": "Goblin Warrior",
    "challenge_rating": 0.25, "armor_class": 15, "hit_points": 10,
    "ability_scores": {"strength": 8, "dexterity": 15}, "initiative_bonus": 2,
    "actions": [
        {"name": "Scimitar", "desc": "Melee Attack Roll: +4...", "attacks": [SCIMITAR_ATTACK]},
    ],
}
SRD_PACK = {"id": "srd-5.2", "name": "SRD 5.2.1", "rules_version": "2024"}


def test_local_key():
    assert local_key("srd-2024_goblin-warrior") == "goblin-warrior"


# The three forms in the real data: dice, dice + bonus, a flat number
@pytest.mark.parametrize("text, expected", [
    ("2d8", (2, 8, 0)),
    ("1D6", (1, 6, 0)),
    ("1d4 + 1", (1, 4, 1)),      # Magic Missile
    ("10d6 + 40", (10, 6, 40)),  # Disintegrate
    ("1", (0, 0, 1)),            # Blowgun
])
def test_parse_dice(text, expected):
    assert parse_dice(text) == expected


# Anything else is refused with one clear message
@pytest.mark.parametrize("text", ["d6", "2d", "2x8", "2d8+", "2d8-1", "", "abc"])
def test_parse_dice_rejects_bad_text(text):
    with pytest.raises(ValueError, match="Bad dice"):
        parse_dice(text)


# The numbers come back as ints, ready to roll
def test_parse_dice_returns_ints():
    assert all(type(part) is int for part in parse_dice("2d8 + 3"))


# An attack is flattened into our own format
def test_attack_summary():
    summary = attack_summary(SCIMITAR_ATTACK)
    assert summary == {
        "name": "Scimitar attack", "to_hit": 4, "damage_dice": "1d6",
        "damage_bonus": 2, "damage_type": "slashing", "reach": 5, "range": None,
    }


# No dice to roll: the real Octopus (0 dice, no die type, flat 1) and an
# attack with no damage at all
@pytest.mark.parametrize("changes, bonus, damage_type", [
    ({"damage_die_count": 0, "damage_die_type": None, "damage_bonus": 1}, 1, "slashing"),
    ({"damage_die_count": None, "damage_die_type": None, "damage_bonus": None,
      "damage_type": None}, 0, None),
])
def test_attack_summary_without_dice(changes, bonus, damage_type):
    summary = attack_summary({**SCIMITAR_ATTACK, **changes})
    assert summary["damage_dice"] is None
    assert summary["damage_bonus"] == bonus
    assert summary["damage_type"] == damage_type


# Every attack of every action is flattened; an action without attacks adds none
def test_monster_row_flattens_attacks():
    shortbow = {**SCIMITAR_ATTACK, "name": "Shortbow attack", "range": 80}
    raw = {**GOBLIN_WARRIOR, "actions": GOBLIN_WARRIOR["actions"] + [
        {"name": "Shortbow", "desc": "Ranged Attack Roll: +4...", "attacks": [shortbow]},
        {"name": "Multiattack", "desc": "It makes two attacks.", "attacks": []},
    ]}
    row = monster_row(raw, "srd-5.2")

    assert row["key"] == "goblin-warrior"
    assert row["pack"] == "srd-5.2"
    assert [a["name"] for a in row["data"]["attacks"]] == ["Scimitar attack", "Shortbow attack"]
    assert [a["name"] for a in row["data"]["actions"]] == ["Scimitar", "Shortbow", "Multiattack"]


def fireball(pack, dice):
    return {"pack": pack, "key": "fireball", "name": "Fireball", "level": 3,
            "school": "evocation", "saving_throw": "dexterity", "attack_roll": 0,
            "dice": dice, "concentration": 0, "data": {"range": "150 feet"}}


@pytest.fixture
def content():
    """An in-memory database with Fireball in two packs and one monster."""
    conn = connect(":memory:")
    add_pack(conn, SRD_PACK)
    add_pack(conn, {"id": "my-homebrew", "name": "Homebrew", "rules_version": "2024"})
    add_rows(conn, "spells", [fireball("srd-5.2", "8d6"), fireball("my-homebrew", "10d6")])
    add_rows(conn, "monsters", [monster_row(GOBLIN_WARRIOR, "srd-5.2")])
    return conn


# Names match in any case, and the JSON data comes back as a dict
def test_find_by_name_ignores_case(content):
    found = find_by_name(content, "monsters", "goblin WARRIOR", ["srd-5.2"])
    assert found["name"] == "Goblin Warrior"
    assert found["armor_class"] == 15
    assert found["data"]["attacks"][0]["damage_dice"] == "1d6"


# The pack later in the list wins; swap the order and the other one does
@pytest.mark.parametrize("packs, dice", [
    (["srd-5.2"], "8d6"),
    (["srd-5.2", "my-homebrew"], "10d6"),
    (["my-homebrew", "srd-5.2"], "8d6"),
])
def test_find_by_name_later_pack_wins(content, packs, dice):
    assert find_by_name(content, "spells", "Fireball", packs)["dice"] == dice


# Disabled packs, no packs and unknown names find nothing
@pytest.mark.parametrize("name, packs", [
    ("Fireball", ["other-pack"]),
    ("Fireball", []),
    ("Wish", ["srd-5.2"]),
])
def test_find_by_name_returns_none(content, name, packs):
    assert find_by_name(content, "spells", name, packs) is None


# Table names can't be "?" placeholders, so only known tables are allowed
def test_find_by_name_refuses_unknown_tables(content):
    with pytest.raises(ValueError, match="Unknown table"):
        find_by_name(content, "spells; DROP TABLE spells", "Fireball", ["srd-5.2"])


# The real pack manifest is complete and matches the attribution file
def test_srd_manifest_is_complete():
    import json
    from pathlib import Path

    manifest = json.loads(Path("packs/srd-5.2/manifest.json").read_text(encoding="utf-8"))
    for field in ("id", "name", "rules_version", "license", "attribution"):
        assert manifest[field]
    assert manifest["rules_version"] == "2024"
    assert "Creative Commons Attribution 4.0" in manifest["attribution"]
