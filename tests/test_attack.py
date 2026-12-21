from dnd_ai.rules.attack import perform_attack
from dnd_ai.rules.character import Character
from dnd_ai.rules.weapon import LONGSWORD, SHORTSWORD


class SequenceDice:
    """Fake dice that roll the given values in order."""

    def __init__(self, *values):
        self.values = list(values)

    def randint(self, a, b):
        return self.values.pop(0)


def make_rogue():
    return Character("Rogue", {"dex": 16})


def make_goblin(hp=10):
    return Character("Goblin", {"dex": 14}, armor_class=13, max_hp=hp, hp=hp)


# 10 + 5 hits AC 13, then 1d6 + 3 with a roll of 4 deals 7 damage
def test_hit_deals_damage():
    goblin = make_goblin()
    result = perform_attack(make_rogue(), goblin, SHORTSWORD, rng=SequenceDice(10, 4))
    assert result.attack.hit is True
    assert result.damage == 7
    assert result.target_hp == 3
    assert result.target_down is False
    assert goblin.hp == 3


# 5 + 5 misses AC 13; only one roll is given, so rolling damage would fail
def test_miss_deals_no_damage():
    goblin = make_goblin()
    result = perform_attack(make_rogue(), goblin, SHORTSWORD, rng=SequenceDice(5))
    assert result.attack.hit is False
    assert result.damage == 0
    assert result.target_hp == 10
    assert result.target_down is False
    assert goblin.hp == 10


# A critical 1d6 + 3 rolls two dice: 4 + 5 + 3 = 12 damage
def test_critical_hit_doubles_damage_dice():
    goblin = make_goblin(hp=20)
    result = perform_attack(make_rogue(), goblin, SHORTSWORD, rng=SequenceDice(20, 4, 5))
    assert result.attack.hit is True
    assert result.attack.critical is True
    assert result.damage == 12
    assert result.target_hp == 8
    assert result.target_down is False
    assert goblin.hp == 8


# 7 damage takes down a goblin with 5 HP
def test_hit_takes_down_target():
    goblin = make_goblin(hp=5)
    result = perform_attack(make_rogue(), goblin, SHORTSWORD, rng=SequenceDice(10, 4))
    assert result.attack.hit is True
    assert result.damage == 7
    assert result.target_hp == 0
    assert result.target_down is True
    assert goblin.hp == 0


def make_sneaky_rogue():
    return Character("Rogue", {"dex": 16, "str": 9}, sneak_attack_dice=1)


# With advantage and a finesse weapon: 4 + 3 + Sneak Attack 5 = 12
def test_sneak_attack_adds_d6_with_advantage():
    goblin = make_goblin(hp=20)
    result = perform_attack(make_sneaky_rogue(), goblin, SHORTSWORD,
                            rng=SequenceDice(3, 10, 4, 5), advantage=True)
    assert result.sneak_attack is True
    assert result.damage == 12
    assert goblin.hp == 8


# No advantage, no Sneak Attack (only one d20 and one damage die are rolled)
def test_no_sneak_attack_without_advantage():
    result = perform_attack(make_sneaky_rogue(), make_goblin(hp=20), SHORTSWORD,
                            rng=SequenceDice(10, 4))
    assert result.sneak_attack is False
    assert result.damage == 7


# A longsword is not a finesse weapon, so no Sneak Attack even with advantage
def test_no_sneak_attack_with_non_finesse_weapon():
    rogue = Character("Rogue", {"dex": 16, "str": 16}, sneak_attack_dice=1)
    result = perform_attack(rogue, make_goblin(hp=20), LONGSWORD,
                            rng=SequenceDice(3, 10, 4), advantage=True)
    assert result.sneak_attack is False
    assert result.damage == 7


# Advantage cancelled by disadvantage means no Sneak Attack
def test_cancelled_advantage_means_no_sneak_attack():
    result = perform_attack(make_sneaky_rogue(), make_goblin(hp=20), SHORTSWORD,
                            rng=SequenceDice(10, 4), advantage=True, disadvantage=True)
    assert result.sneak_attack is False


# On a critical hit the Sneak Attack dice are doubled too: 4+5 + 3 + 6+2 = 20
def test_sneak_attack_dice_double_on_crit():
    goblin = make_goblin(hp=30)
    result = perform_attack(make_sneaky_rogue(), goblin, SHORTSWORD,
                            rng=SequenceDice(2, 20, 4, 5, 6, 2), advantage=True)
    assert result.attack.critical is True
    assert result.damage == 20


# A miss deals nothing, Sneak Attack or not
def test_sneak_attack_needs_a_hit():
    goblin = make_goblin()
    result = perform_attack(make_sneaky_rogue(), goblin, SHORTSWORD,
                            rng=SequenceDice(2, 3), advantage=True)
    assert result.damage == 0
    assert result.sneak_attack is False

