import random
from dataclasses import dataclass

from dnd_ai.rules.character import Character
from dnd_ai.rules.combat import AttackResult, roll_attack
from dnd_ai.rules.damage import roll_damage
from dnd_ai.rules.health import take_damage
from dnd_ai.rules.weapon import Weapon


@dataclass
class WeaponAttackResult:
    """Outcome of a full weapon attack, including damage."""

    attack: AttackResult
    damage: int
    target_hp: int
    target_down: bool


def perform_attack(
    attacker: Character, target: Character, weapon: Weapon, rng=random
) -> WeaponAttackResult:
    """Attack a target with a weapon and apply any damage.

    Assumes the attacker is proficient with the weapon.
    """
    # Proficiency applies to the attack roll but not to damage
    modifier = attacker.ability_modifier(weapon.ability)
    bonus = modifier + attacker.proficiency_bonus
    attack = roll_attack(bonus, target.armor_class, rng=rng)

    # A miss deals no damage, so no damage dice are rolled
    if not attack.hit:
        return WeaponAttackResult(attack, 0, target.hp, target_down=False)

    # A critical hit is passed on so the damage dice are doubled
    damage = roll_damage(
        weapon.dice_count,
        weapon.dice_sides,
        modifier,
        critical=attack.critical,
        rng=rng,
    )
    take_damage(target, damage.total)

    # The target is down at 0 HP
    return WeaponAttackResult(
        attack, damage.total, target.hp, target_down=(target.hp == 0)
    )
