from dnd_ai.rules.character import Character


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
