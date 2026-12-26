import pytest

from tests.fakes import SequenceDice

from dnd_ai.agent.round import run_enemy_turns
from dnd_ai.agent.scene import new_game_from_content, system_prompt
from dnd_ai.content.convert import monster_row, weapon_row
from dnd_ai.content.db import add_pack, add_rows, connect
from dnd_ai.content.loader import load_monster, load_weapon, monster_profile
from dnd_ai.rules.attack import AttackProfile, resolve_attack, weapon_profile
from dnd_ai.rules.character import Character
from dnd_ai.rules.weapon import SHORTSWORD
from tests.test_content import GOBLIN_WARRIOR, SCIMITAR_ATTACK, SRD_PACK

SCIMITAR = AttackProfile("Scimitar attack", to_hit=4, dice_count=1, dice_sides=6,
                         damage_bonus=2, damage_type="slashing")


def target(ac=12, hp=12):
    return Character("Rogue", {"dex": 16}, armor_class=ac, max_hp=hp, hp=hp)


# A hit: 10 + 4 = 14 beats AC 12; damage 3 + 2 = 5
def test_resolve_attack_hits_and_deals_damage():
    rogue = target()
    result = resolve_attack(SCIMITAR, rogue, rng=SequenceDice(10, 3))
    assert result.attack.hit is True
    assert result.damage == 5
    assert rogue.hp == 7


# A miss: 2 + 4 = 6 is under AC 12, so nothing is rolled for damage
def test_resolve_attack_miss_leaves_hp():
    rogue = target()
    result = resolve_attack(SCIMITAR, rogue, rng=SequenceDice(2))  # one die: no damage roll
    assert result.attack.hit is False
    assert result.damage == 0 and rogue.hp == 12


# A natural 20 doubles the damage dice: 3 + 4 + 2
def test_resolve_attack_critical_rolls_dice_twice():
    rogue = target()
    result = resolve_attack(SCIMITAR, rogue, rng=SequenceDice(20, 3, 4))
    assert result.attack.critical is True
    assert result.damage == 9
    assert result.damage_rolls == [3, 4]


# Flat damage (the Octopus): exactly the bonus, no damage dice rolled
def test_resolve_attack_flat_damage():
    tentacles = AttackProfile("Tentacles attack", 4, 0, 0, 1, "bludgeoning")
    rogue = target()
    result = resolve_attack(tentacles, rogue, rng=SequenceDice(10))  # one die: the d20
    assert result.damage == 1 and rogue.hp == 11


# The dice given are the dice rolled: an unused rng would break this test
def test_resolve_attack_uses_the_given_rng():
    result = resolve_attack(SCIMITAR, target(), rng=SequenceDice(2, 15, 3), advantage=True)
    assert result.attack.rolls == [2, 15]


# A player's numbers are worked out from Dex and proficiency
def test_weapon_profile():
    rogue = Character("Rogue", {"dex": 16})
    profile = weapon_profile(rogue, SHORTSWORD)
    assert (profile.to_hit, profile.dice_count, profile.dice_sides, profile.damage_bonus) == (5, 1, 6, 3)
    assert profile.name == "Shortsword"


# A monster's numbers come as given; a bonus inside the dice text joins the bonus
@pytest.mark.parametrize("dice, bonus, expected", [
    ("1d6", 2, (1, 6, 2)),
    ("1d4 + 1", 2, (1, 4, 3)),
    (None, 1, (0, 0, 1)),
])
def test_monster_profile(dice, bonus, expected):
    attack = {**SCIMITAR_ATTACK, "name": "X", "to_hit": 4, "damage_dice": dice,
              "damage_bonus": bonus, "damage_type": "slashing"}
    profile = monster_profile(attack)
    assert (profile.dice_count, profile.dice_sides, profile.damage_bonus) == expected
    assert profile.to_hit == 4


SHORTSWORD_RAW = {
    "key": "srd-2024_shortsword", "name": "Shortsword", "damage_dice": "1d6",
    "damage_type": {"name": "Piercing", "key": "piercing"},
    "properties": [{"property": {"name": "Finesse", "type": None}},
                   {"property": {"name": "Light", "type": None}},
                   {"property": {"name": "Vex", "type": "Mastery"}}],
    "is_simple": False, "range": 0, "long_range": 0,
}


@pytest.fixture
def content():
    conn = connect(":memory:")
    add_pack(conn, SRD_PACK)
    add_rows(conn, "monsters", [monster_row(GOBLIN_WARRIOR, "srd-5.2")])
    add_rows(conn, "weapons", [weapon_row(SHORTSWORD_RAW, "srd-5.2")])
    return conn


# A monster from the database: short ability names, its AC and HP, its attack
def test_load_monster(content):
    goblin, attack = load_monster(content, "goblin warrior", ["srd-5.2"])
    assert goblin.name == "Goblin Warrior"
    assert goblin.abilities == {"str": 8, "dex": 15}
    assert (goblin.armor_class, goblin.max_hp, goblin.hp) == (15, 10, 10)
    assert attack.name == "Scimitar attack" and attack.to_hit == 4


def test_load_monster_unknown_name(content):
    with pytest.raises(ValueError):
        load_monster(content, "Beholder", ["srd-5.2"])


# A finesse weapon from the database uses Dexterity
def test_load_weapon(content):
    sword = load_weapon(content, "Shortsword", ["srd-5.2"])
    assert (sword.dice_count, sword.dice_sides, sword.ability, sword.finesse) == (1, 6, "dex", True)


# The whole scene from the database: enemy, alias, prompt, and its own attack
def test_new_game_from_content(content):
    state = new_game_from_content(content)
    assert list(state.enemies) == ["Goblin Warrior"]
    assert state.enemy_aliases["哥布林"] == "Goblin Warrior"
    assert "Goblin Warrior" in system_prompt(state)

    lines = run_enemy_turns(state, rng=SequenceDice(2))  # a miss
    assert lines == ["Goblin Warrior attacks Rogue with a scimitar and MISSES (Rogue takes no damage)."]
