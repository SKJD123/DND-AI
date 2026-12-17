import pytest
from dnd_ai.rules.character import Character
from dnd_ai.rules.checks import roll_check


class FixedDice:
    """Fake dice that always roll the same value."""

    def __init__(self, value):
        self.value = value

    def randint(self, a, b):
        return self.value


def make_rogue():
    return Character("Test", {"dex": 16, "str": 9, "wis": 10}, skills={"stealth"})


def test_proficient_skill_meets_dc():
    result = roll_check(make_rogue(), "stealth", 15, rng=FixedDice(10))
    assert result.modifier == 5
    assert result.total == 15
    assert result.success is True


# The same roll fails when the DC is one higher than the total
def test_proficient_skill_lower_than_dc():
    result = roll_check(make_rogue(), "stealth", 16, rng=FixedDice(10))
    assert result.modifier == 5
    assert result.total == 15
    assert result.success is False

# No proficiency bonus is added, and a score of 9 rounds down to -1
def test_non_proficient_skill_has_no_bonus():
    result = roll_check(make_rogue(), "athletics", 15, rng=FixedDice(10))
    assert result.modifier == -1

# Unknown skills are rejected with a clear error
def test_unknown_skill_raises_error():
    with pytest.raises(ValueError):
        roll_check(make_rogue(), "cooking", 10)