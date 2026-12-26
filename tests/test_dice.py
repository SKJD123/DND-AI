from tests.fakes import SequenceDice

from dnd_ai.rules.dice import roll_d20


# A normal roll uses one die
def test_normal_roll_uses_one_die():
    dice = SequenceDice(12)
    assert roll_d20(dice) == (12, [12])
    assert dice.values == []


# Advantage keeps the higher of two dice
def test_advantage_keeps_higher():
    assert roll_d20(SequenceDice(5, 17), advantage=True) == (17, [5, 17])


# Disadvantage keeps the lower of two dice
def test_disadvantage_keeps_lower():
    assert roll_d20(SequenceDice(5, 17), disadvantage=True) == (5, [5, 17])


# Both together cancel out: one die, no choice
def test_advantage_and_disadvantage_cancel():
    dice = SequenceDice(9, 18)
    assert roll_d20(dice, advantage=True, disadvantage=True) == (9, [9])
    assert dice.values == [18]
