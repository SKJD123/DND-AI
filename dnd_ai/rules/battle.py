import random
from dataclasses import dataclass, field

from dnd_ai.rules.attack import perform_attack
from dnd_ai.rules.character import Character
from dnd_ai.rules.dice import roll_d20
from dnd_ai.rules.weapon import Weapon


@dataclass
class Combatant:
    """A character and the weapon they fight with."""

    character: Character
    weapon: Weapon


@dataclass
class BattleResult:
    """Outcome of a one-on-one battle."""

    winner: str | None  # None if nobody won in time
    rounds: int
    log: list[str] = field(default_factory=list)


def roll_initiative(
    character: Character,
    rng=random,
    advantage: bool = False,
    disadvantage: bool = False,
) -> int:
    """Roll a d20 and add the character's Dexterity modifier.

    A surprised creature rolls with disadvantage.
    """
    dex_modifier = character.ability_modifier("dex")
    roll, _ = roll_d20(rng, advantage=advantage, disadvantage=disadvantage)
    return roll + dex_modifier


def run_battle(
    a: Combatant, b: Combatant, rng=random, max_rounds: int = 100
) -> BattleResult:
    """Fight until one side is down or max_rounds is reached."""
    # The higher initiative goes first; a wins ties
    initiative_a = roll_initiative(a.character, rng=rng)
    initiative_b = roll_initiative(b.character, rng=rng)
    if initiative_a >= initiative_b:
        order = [(a, b), (b, a)]
    else:
        order = [(b, a), (a, b)]

    # Each round, both sides attack once in order
    rounds = 0
    log = []
    while rounds < max_rounds:
        rounds += 1
        for attacker, target in order:
            attack = perform_attack(attacker.character, target.character, attacker.weapon, rng=rng)

            # Keep a readable log of every attack
            if attack.attack.critical:
                log.append(f"{attacker.character.name} critical strike {target.character.name} for {attack.damage}")
            elif attack.attack.hit:
                log.append(f"{attacker.character.name} hit {target.character.name} for {attack.damage}")
            else:
                log.append(f"{attacker.character.name} missed the attack on {target.character.name}")

            # Stop at once so a downed target cannot strike back
            if attack.target_down:
                return BattleResult(attacker.character.name, rounds, log)

    # Nobody won within max_rounds
    return BattleResult(None, max_rounds, log)
