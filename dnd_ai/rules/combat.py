import random
from dataclasses import dataclass


@dataclass
class AttackResult:
    """Outcome of a single attack roll."""

    roll: int
    total: int
    hit: bool
    critical: bool


def roll_attack(attack_bonus: int, target_ac: int, rng=random) -> AttackResult:
    """Roll a d20 attack against a target's armor class (AC).

    Pass a custom rng to get predictable rolls in tests.
    """
    # Roll the d20 and add the attack bonus
    roll = rng.randint(1, 20)
    total = roll + attack_bonus

    # A natural 20 always hits and is a critical hit
    if roll == 20:
        return AttackResult(roll, total, True, True)

    # A natural 1 always misses
    if roll == 1:
        return AttackResult(roll, total, False, False)

    # Otherwise, hit if the total meets or beats the AC
    if total >= target_ac:
        hit = True
    else:
        hit = False

    return AttackResult(roll, total, hit, False)
