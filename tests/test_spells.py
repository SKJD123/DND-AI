import json

import pytest

from tests.fakes import SequenceDice

from dnd_ai.agent.scene import make_hero
from dnd_ai.agent.state import GameState
from dnd_ai.agent.tools import execute_tool
from dnd_ai.rules.character import Character
from dnd_ai.rules.inventory import Inventory
from dnd_ai.rules.saves import roll_save
from dnd_ai.rules.spells import SpellProfile, resolve_spell, spell_attack_bonus, spell_save_dc
from dnd_ai.rules.weapon import SHORTSWORD

FIRE_BOLT = SpellProfile("Fire Bolt", 0, "attack", 1, 10, 0, damage_type="fire")
BURNING_HANDS = SpellProfile("Burning Hands", 1, "save", 3, 6, 0, save_ability="dex",
                             half_on_success=True, damage_type="fire")
SACRED_FLAME = SpellProfile("Sacred Flame", 0, "save", 1, 8, 0, save_ability="dex")


def wizard():
    return make_hero("wizard")[0]


def goblin(hp=20):
    return Character("Goblin", {"dex": 14}, armor_class=13, max_hp=hp, hp=hp)


# A level 1 wizard with Int 16: DC 8 + 2 + 3 = 13, spell attack +5
def test_wizard_numbers():
    assert spell_save_dc(wizard()) == 13
    assert spell_attack_bonus(wizard()) == 5


# Fire Bolt is an attack roll: 10 + 5 = 15 beats AC 13, then 1d10 = 7
def test_attack_spell_hits():
    target = goblin()
    result = resolve_spell(FIRE_BOLT, wizard(), target, rng=SequenceDice(10, 7))
    assert result.attack.hit and result.damage == 7 and target.hp == 13


# A save meets the DC or it doesn't; a 20 or a 1 is nothing special
@pytest.mark.parametrize("roll, dc, success", [
    (11, 13, True),    # 11 + 2 = 13: meeting the DC counts
    (10, 13, False),
    (20, 25, False),   # a natural 20 still falls short
    (1, 2, True),      # a natural 1 still makes it
])
def test_roll_save(roll, dc, success):
    result = roll_save(goblin(), "dex", dc, rng=SequenceDice(roll))
    assert result.total == roll + 2
    assert result.success is success


# Burning Hands: a failed save takes all of it, a success half, rounded down
@pytest.mark.parametrize("save_roll, damage, hp", [
    (5, 15, 5),     # 5 + 2 = 7 fails DC 13: 4 + 5 + 6 = 15
    (15, 7, 13),    # 17 succeeds: 15 // 2 = 7
])
def test_save_spell_full_or_half(save_roll, damage, hp):
    target = goblin()
    result = resolve_spell(BURNING_HANDS, wizard(), target, rng=SequenceDice(save_roll, 4, 5, 6))
    assert result.damage == damage          # what was really taken, not what was rolled
    assert target.hp == hp
    assert result.save is not None
    assert result.damage_rolls == [4, 5, 6]


# Sacred Flame: a success takes nothing, though the dice were rolled
def test_save_spell_without_half():
    target = goblin()
    result = resolve_spell(SACRED_FLAME, wizard(), target, rng=SequenceDice(15, 6))
    assert result.damage == 0 and target.hp == 20
    assert result.save.success is True
    assert result.damage_rolls == [6]


def wizard_game():
    state = GameState(make_hero("wizard")[0], SHORTSWORD, Inventory(),
                      {"Goblin": goblin()}, spellbook={"Fire Bolt": FIRE_BOLT,
                                                       "Burning Hands": BURNING_HANDS})
    return state


def cast(state, spell, dice):
    state.action_used = ""  # each cast here is its own turn: one Action each
    return json.loads(execute_tool(state, "cast_spell", {"spell": spell, "target": "Goblin"},
                                   rng=SequenceDice(*dice)))


# A levelled spell spends a slot, a cantrip doesn't; no slots left is an error
def test_cast_spell_spends_slots():
    state = wizard_game()
    cast(state, "Fire Bolt", (10, 8, 2, 1))        # initiative 10, 8; attack 2: a miss
    assert state.player.spell_slots == {1: 2}
    cast(state, "Burning Hands", (5, 1, 1, 1))     # fails the save: 3 damage
    cast(state, "burning hands", (5, 1, 1, 1))     # any case works
    assert state.player.spell_slots == {1: 0}

    hp = state.enemies["Goblin"].hp
    result = cast(state, "Burning Hands", ())
    assert "No level 1 spell slots left" in result["error"]
    assert state.enemies["Goblin"].hp == hp


# What the DM is told matches what happened
def test_cast_spell_reports_real_damage():
    state = wizard_game()
    result = cast(state, "Burning Hands", (10, 8, 15, 4, 5, 6))  # the save succeeds: 7
    assert result["damage"] == 7
    assert "resists" in result["summary"] and "7 damage" in result["summary"]
    save = [e for e in state.rolls if e.kind == "save"]
    assert len(save) == 1 and save[0].visible is False  # the DM's roll


# Who can't cast what: all errors, so the turn isn't used
@pytest.mark.parametrize("hero, spell, message", [
    ("rogue", "Fire Bolt", "can't cast spells"),
    ("wizard", "Fireball", "doesn't know"),
    ("wizard", "Magic Missile", "isn't supported"),
])
def test_cast_spell_refusals(hero, spell, message):
    state = wizard_game()
    state.player = make_hero(hero)[0]
    result = cast(state, spell, ())
    assert message in result["error"]
    assert state.enemies["Goblin"].hp == 20


# The real data, loaded the way the game loads it
@pytest.mark.skipif(not __import__("pathlib").Path("data/content.db").exists(),
                    reason="needs python -m scripts.import_content")
@pytest.mark.parametrize("name, kind, dice, save, half", [
    ("fire bolt", "attack", (1, 10, 0), None, False),
    ("Burning Hands", "save", (3, 6, 0), "dex", True),
    ("Sacred Flame", "save", (1, 8, 0), "dex", False),
    ("Fireball", "save", (8, 6, 0), "dex", True),
    ("Thunderwave", "save", (2, 8, 0), "con", True),
])
def test_load_spell_from_real_data(name, kind, dice, save, half):
    from dnd_ai.content.db import CONTENT_DB, connect
    from dnd_ai.content.loader import load_spell
    spell = load_spell(connect(CONTENT_DB), name, ["srd-5.2"])
    assert spell.name.lower() == name.lower() and spell.name[0].isupper()
    assert spell.kind == kind
    assert (spell.dice_count, spell.dice_sides, spell.bonus) == dice
    assert spell.save_ability == save
    assert spell.half_on_success is half


# A wizard's spellbook skips what the game can't cast, instead of crashing
@pytest.mark.skipif(not __import__("pathlib").Path("data/content.db").exists(),
                    reason="needs python -m scripts.import_content")
def test_wizard_game_loads():
    from dnd_ai.agent.scene import new_game_from_content
    from dnd_ai.content.db import CONTENT_DB, connect
    state = new_game_from_content(connect(CONTENT_DB), hero="wizard")
    assert set(state.spellbook) == {"Fire Bolt", "Burning Hands"}
    assert "Magic Missile" in state.player.known_spells


# A spell with neither an attack roll nor a save is "auto" - never None
def test_load_spell_auto_kind():
    from dnd_ai.content.db import add_pack, add_rows, connect
    from dnd_ai.content.loader import load_spell
    conn = connect(":memory:")
    add_pack(conn, {"id": "test", "name": "Test", "rules_version": "2024"})
    add_rows(conn, "spells", [{
        "pack": "test", "key": "arcane-dart", "name": "Arcane Dart", "level": 0,
        "school": "evocation", "saving_throw": None, "attack_roll": 0, "dice": "1d4 + 1",
        "concentration": 0, "data": {"desc": "A dart that always hits.", "damage_types": ["force"]},
    }])
    spell = load_spell(conn, "arcane dart", ["test"])
    assert spell.kind == "auto"
    assert (spell.dice_count, spell.dice_sides, spell.bonus) == (1, 4, 1)
