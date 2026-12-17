import pytest
from dnd_ai.rules.character import Character
from dnd_ai.rules.health import heal, take_damage


def make_fighter(hp=12):
    return Character("Test", {"str": 16}, max_hp=12, hp=hp)


# Damage updates the character and returns the new HP
def test_damage_reduces_hp():
    fighter = make_fighter()
    assert take_damage(fighter, 5) == 7
    assert fighter.hp == 7


# 20 damage to a fighter with 12 HP leaves 0 HP, not -8
def test_damage_stops_at_zero_hp():
    fighter = make_fighter()
    assert take_damage(fighter, 20) == 0
    assert fighter.hp == 0

# Healing 10 at 5 HP stops at the maximum of 12 HP
def test_healing_stops_at_max_hp():
    fighter = make_fighter(hp=5)
    assert heal(fighter, 10) == 12
    assert fighter.hp == 12

# Negative damage and negative healing are both rejected
def test_negative_amounts_raise_error():
    fighter = make_fighter()
    with pytest.raises(ValueError):
        take_damage(fighter, -1)
    with pytest.raises(ValueError):
        heal(fighter, -1)
