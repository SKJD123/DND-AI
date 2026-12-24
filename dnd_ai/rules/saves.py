"""Saving throws: the target rolls to resist an effect.

An attack roll is the attacker's d20 against the target's AC. A saving throw
turns it round: the TARGET rolls a d20 + an ability modifier against the
caster's save DC. Same d20, the other side of the table.
"""
import random
from dataclasses import dataclass

from dnd_ai.rules.character import Character


@dataclass
class SaveResult:
    roll: int
    modifier: int
    total: int
    success: bool


def roll_save(creature: Character, ability: str, dc: int, rng=random) -> SaveResult:
    """Roll a saving throw: d20 + the ability's modifier, succeeding at dc or more.

    Unlike attack rolls, a 20 or a 1 on a save is nothing special in these
    rules: only the total counts. (Proficient saves add the proficiency bonus;
    our monsters don't track that yet, so it's the modifier alone.)
    """
    # Only the total counts: a 20 or a 1 on a save isn't special
    modifier = creature.ability_modifier(ability)
    roll = rng.randint(1, 20)
    total = roll + modifier
    return SaveResult(roll, modifier, total, total >= dc)
