import pytest

from fakes import SequenceDice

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


# TODO 1: a miss (d20 2: 2 + 4 = 6 < 12) deals no damage and leaves hp alone
# TODO 2: a natural 20 is a critical hit and rolls the damage dice twice
#         (SequenceDice(20, 3, 4): 3 + 4 + 2 = 9)
# TODO 3: flat damage (dice_count 0, damage_bonus 1, like the Octopus) deals
#         exactly 1 on a hit, and the dice are never rolled for damage
# TODO 4: weapon_profile of a Dex 16 character with SHORTSWORD has to_hit 5
#         (+3 dex, +2 proficiency), 1d6 and damage_bonus 3
# TODO 5: monster_profile turns {"damage_dice": "1d4 + 1", "damage_bonus": 2, ...}
#         into dice 1d4 with damage_bonus 3, and damage_dice None into 0 dice
# TODO 6: with an ":memory:" database holding GOBLIN_WARRIOR and a Shortsword,
#         load_monster gives a Character with abilities {"str": 8, "dex": 15},
#         AC 15, 10 HP and the scimitar attack; an unknown name raises ValueError
# TODO 7: new_game_from_content builds a game whose enemy is "Goblin Warrior",
#         "哥布林" is an alias for it, system_prompt names it, and an enemy turn
#         (run_enemy_turns) attacks "with a scimitar"
