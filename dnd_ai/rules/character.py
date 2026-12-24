from dataclasses import dataclass, field

@dataclass
class Character:
    """A character's basic stats used by the rules code."""

    name: str
    abilities: dict[str, int]  # e.g. {"dex": 16}
    proficiency_bonus: int = 2
    skills: set[str] = field(default_factory=set)  # proficient skills
    armor_class: int = 10
    max_hp: int = 10
    hp: int = 10  # current hit points
    sneak_attack_dice: int = 0  # d6s of Sneak Attack (a level 1 rogue has 1)
    spellcasting_ability: str | None = None  # "int" for a wizard; None = no spells
    spell_slots: dict[int, int] = field(default_factory=dict)  # level -> slots left
    known_spells: list[str] = field(default_factory=list)  # spell names, e.g. "Fire Bolt"

    def ability_modifier(self, ability: str) -> int:
        """Return the modifier for an ability, e.g. a score of 16 gives +3."""
        # Floor division rounds down, so a score of 9 gives -1
        return (self.abilities[ability] - 10) // 2
