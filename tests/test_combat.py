from dnd_ai.rules.combat import roll_attack


class FixedDice:
    """Fake dice that always roll the same value."""

    def __init__(self, value):
        self.value = value

    def randint(self, a, b):
        return self.value


# Meeting the AC exactly counts as a hit
def test_attack_hits_when_total_meets_ac():
    result = roll_attack(attack_bonus=5, target_ac=15, rng=FixedDice(10))
    assert result.total == 15
    assert result.hit is True
    assert result.critical is False


# The same attack misses when the AC is one higher than the total
def test_attack_misses_when_total_below_ac():
    result = roll_attack(attack_bonus=5, target_ac=16, rng=FixedDice(10))
    assert result.total == 15
    assert result.hit is False
    assert result.critical is False

# A natural 20 hits and is critical even when the total is below the AC
def test_attack_hits_when_natural_twenty():
    result = roll_attack(attack_bonus=0, target_ac=30, rng=FixedDice(20))
    assert result.hit is True
    assert result.critical is True

# A natural 1 misses even when the total beats the AC
def test_attack_misses_on_natural_one():
    result = roll_attack(attack_bonus=+10, target_ac=5, rng=FixedDice(1))
    assert result.hit is False
    assert result.critical is False
