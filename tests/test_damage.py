from dnd_ai.rules.damage import roll_damage


class FixedDice:
    """Fake dice that always roll the same value."""

    def __init__(self, value):
        self.value = value

    def randint(self, a, b):
        return self.value


# 1d8 + 3 with a roll of 5 deals 8 damage
def test_normal_damage_adds_modifier():
    result = roll_damage(1, 8, 3, rng=FixedDice(5))
    assert result.rolls == [5]
    assert result.total == 8


# A critical 1d8 + 3 rolls two dice but adds the modifier once
def test_critical_damage_doubles_dice_only():
    result = roll_damage(1, 8, 3, critical=True, rng=FixedDice(5))
    assert result.rolls == [5, 5]
    assert result.total == 13

# 2d6 + 2 rolls two dice without a critical hit
def test_normal_damage_rolls_multiple_dice():
    result = roll_damage(2, 6, 2, rng=FixedDice(5))
    assert result.rolls == [5, 5]
    assert result.total == 12

# A roll of 1 with a -3 modifier deals 0 damage, not -2
def test_damage_never_goes_below_zero():
    result = roll_damage(1, 8, -3, rng=FixedDice(1))
    assert result.rolls == [1]
    assert result.total == 0
