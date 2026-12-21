from dnd_ai.rules.battle import Combatant, roll_initiative, run_battle
from dnd_ai.rules.character import Character
from dnd_ai.rules.weapon import SHORTSWORD


class SequenceDice:
    """Fake dice that roll the given values in order."""

    def __init__(self, *values):
        self.values = list(values)

    def randint(self, a, b):
        return self.values.pop(0)


class FixedDice:
    """Fake dice that always roll the same value."""

    def __init__(self, value):
        self.value = value

    def randint(self, a, b):
        return self.value


def make_rogue():
    return Combatant(Character("Rogue", {"dex": 16}), SHORTSWORD)


def make_goblin(hp=5):
    character = Character("Goblin", {"dex": 14}, armor_class=13, max_hp=hp, hp=hp)
    return Combatant(character, SHORTSWORD)


# 10 + 3 (dex 16) = 13
def test_initiative_adds_dex_modifier():
    assert roll_initiative(make_rogue().character, rng=FixedDice(10)) == 13


# Initiative 15 and 5, then the rogue hits (10) for 4 + 3 = 7 damage
def test_faster_side_attacks_first_and_wins():
    rogue, goblin = make_rogue(), make_goblin()
    result = run_battle(rogue, goblin, rng=SequenceDice(15, 5, 10, 4))
    assert result.winner == "Rogue"
    assert result.rounds == 1
    assert len(result.log) == 1
    assert rogue.character.hp == 10


# The goblin wins initiative and hits first, but the rogue still wins round 1
def test_slower_side_can_still_win():
    rogue, goblin = make_rogue(), make_goblin()
    result = run_battle(rogue, goblin, rng=SequenceDice(1, 20, 10, 4, 10, 4))
    assert result.winner == "Rogue"
    assert result.rounds == 1
    assert len(result.log) == 2
    assert rogue.character.hp == 4


# Every attack misses, so the battle stops after 3 rounds with 2 attacks each
def test_battle_stops_at_max_rounds():
    rogue, goblin = make_rogue(), make_goblin()
    result = run_battle(rogue, goblin, rng=FixedDice(1), max_rounds=3)
    assert result.winner is None
    assert result.rounds == 3
    assert len(result.log) == 6


# A surprised creature rolls initiative with disadvantage: lower die + dex
def test_surprised_initiative_has_disadvantage():
    rogue = make_rogue().character
    assert roll_initiative(rogue, rng=SequenceDice(18, 6), disadvantage=True) == 9

