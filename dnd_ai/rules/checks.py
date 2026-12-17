import random
from dataclasses import dataclass
from dnd_ai.rules.character import Character

# Maps each skill to the ability score it uses
SKILL_ABILITY = {"stealth": "dex", "athletics": "str", "perception": "wis"}

@dataclass
class CheckResult:
    """Outcome of a single skill check."""

    roll: int
    modifier: int
    total: int
    success: bool

def roll_check(character: Character, skill: str, dc: int, rng=random) -> CheckResult:
    """Roll a d20 skill check against a difficulty class (DC).

    Pass a custom rng to get predictable rolls in tests.
    """
    # Reject unknown skills with a clear message
    if skill not in SKILL_ABILITY:
        raise ValueError(f"Unknown skill: {skill}. Choose from {list(SKILL_ABILITY)}")

    # Start with the modifier of the ability behind this skill
    bonus = character.ability_modifier(SKILL_ABILITY[skill])

    # Add the proficiency bonus only for proficient skills
    if skill in character.skills:
        bonus += character.proficiency_bonus

    # Roll the d20 and add the modifier
    roll = rng.randint(1, 20)
    total = roll + bonus

    # Meeting the DC exactly counts as a success
    if total >= dc:
        return CheckResult(roll, bonus, total, True)
    else:
        return CheckResult(roll, bonus, total, False)