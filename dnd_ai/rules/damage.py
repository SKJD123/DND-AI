import random
from dataclasses import dataclass


@dataclass
class DamageResult:
    """Outcome of a single damage roll."""

    rolls: list[int]
    modifier: int
    total: int


def roll_damage(
    dice_count: int,
    dice_sides: int,
    modifier: int,
    critical: bool = False,
    rng=random,
) -> DamageResult:
    """Roll weapon damage, e.g. 1d8 + 3 is roll_damage(1, 8, 3).

    Pass a custom rng to get predictable rolls in tests.
    """
    # A critical hit doubles the number of dice, not the modifier
    if critical:
        dice_count *= 2

    # Keep each roll so it can be shown to the player
    rolls = []
    for i in range(0,dice_count):
        rolls.append(rng.randint(1, dice_sides))

    # Damage can be reduced to 0 but never below it
    total = sum(rolls) + modifier
    if total < 0:
        total = 0

    return DamageResult(rolls, modifier, total)
