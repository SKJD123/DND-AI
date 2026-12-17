from dataclasses import dataclass, field

@dataclass
class Character:
    """A character's basic stats used by the rules code."""

    name: str
    abilities: dict[str, int]  # e.g. {"dex": 16}
    proficiency_bonus: int = 2
    skills: set[str] = field(default_factory=set)  # proficient skills