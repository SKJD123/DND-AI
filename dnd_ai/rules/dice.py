import random


def roll_d20(rng=random, advantage: bool = False, disadvantage: bool = False) -> tuple[int, list[int]]:
    """Roll a d20, with advantage (keep the higher of two) or disadvantage (the lower).

    Returns (the kept roll, every die rolled), so callers can show both dice.
    Having both advantage and disadvantage cancels out to a single normal roll.
    """
    # Advantage and disadvantage cancel each other, however many sources there are
    if advantage and disadvantage:
        advantage = disadvantage = False

    if not (advantage or disadvantage):
        roll = rng.randint(1, 20)
        return roll, [roll]

    rolls = [rng.randint(1, 20), rng.randint(1, 20)]
    kept = max(rolls) if advantage else min(rolls)
    return kept, rolls
