import random
from dataclasses import dataclass, field

from dnd_ai.rules.dice import roll_d20


@dataclass
class AttackResult:
    """Outcome of a single attack roll."""

    roll: int  # the d20 that counts (the higher or lower one with (dis)advantage)
    total: int
    hit: bool
    critical: bool
    rolls: list[int] = field(default_factory=list)  # every d20 rolled


def roll_attack(
    attack_bonus: int,
    target_ac: int,
    rng=random,
    advantage: bool = False,
    disadvantage: bool = False,
) -> AttackResult:
    """Roll a d20 attack against a target's armor class (AC).

    Pass a custom rng to get predictable rolls in tests.
    """
    # Roll the d20 (two with advantage or disadvantage) and add the attack bonus
    roll, rolls = roll_d20(rng, advantage=advantage, disadvantage=disadvantage)
    total = roll + attack_bonus

    # A natural 20 on the kept die always hits and is a critical hit
    if roll == 20:
        return AttackResult(roll, total, True, True, rolls)

    # A natural 1 on the kept die always misses
    if roll == 1:
        return AttackResult(roll, total, False, False, rolls)

    # Otherwise, hit if the total meets or beats the AC
    return AttackResult(roll, total, total >= target_ac, False, rolls)
