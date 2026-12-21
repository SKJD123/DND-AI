from dataclasses import dataclass


@dataclass(frozen=True)
class Weapon:
    """A weapon's damage dice and the ability it uses."""

    name: str
    dice_count: int
    dice_sides: int
    ability: str  # ability used for attack and damage, e.g. "dex"
    finesse: bool = False  # light, precise weapons; needed for Sneak Attack


SHORTSWORD = Weapon("Shortsword", 1, 6, "dex", finesse=True)
LONGSWORD = Weapon("Longsword", 1, 8, "str")
