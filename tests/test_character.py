import pytest
from dnd_ai.rules.character import Character


# Each (score, expected) pair runs as its own test
@pytest.mark.parametrize(
    "score, expected",
    [
        (16, 3),
        # Zero, negative (rounded down) and high modifiers
        (10, 0),
        (9, -1),
        (20, 5),
    ],
)
def test_ability_modifier(score, expected):
    character = Character("Test", {"dex": score})
    assert character.ability_modifier("dex") == expected
