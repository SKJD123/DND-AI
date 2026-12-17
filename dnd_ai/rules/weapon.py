from dataclasses import dataclass


@dataclass(frozen=True)
class Weapon:
    """A weapon's damage dice and the ability it uses."""

    name: str
    dice_count: int
    dice_sides: int
    ability: str  # ability used for attack and damage, e.g. "dex"


SHORTSWORD = Weapon("Shortsword", 1, 6, "dex")
LONGSWORD = Weapon("Longsword", 1, 8, "str")
