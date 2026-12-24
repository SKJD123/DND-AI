from dnd_ai.rules.character import Character


def condition_of(character: Character) -> str:
    """How hurt a creature looks, for the DM to describe instead of its HP.

    "Bloodied" (half HP or fewer) is the 2024 rules' own term; the others are
    plain descriptions around it.
    """
    if character.hp == 0:
        return "down"
    if character.hp == character.max_hp:
        return "unhurt"
    if character.hp * 2 > character.max_hp:
        return "wounded"
    if character.hp * 4 > character.max_hp:
        return "bloodied"
    return "near death"


def take_damage(character: Character, amount: int) -> int:
    """Reduce the character's HP and return the new HP."""
    # Negative damage would heal the character
    if amount < 0:
        raise ValueError("Damage amount cannot be negative")

    # HP never goes below 0
    character.hp -= amount
    if character.hp < 0:
        character.hp = 0

    return character.hp


def heal(character: Character, amount: int) -> int:
    """Restore the character's HP and return the new HP."""
    # Negative healing would damage the character
    if amount < 0:
        raise ValueError("Healing amount cannot be negative")

    # HP never goes above max_hp
    character.hp += amount
    if character.hp > character.max_hp:
        character.hp = character.max_hp

    return character.hp
