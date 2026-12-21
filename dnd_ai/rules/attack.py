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
    sneak_attack: bool = False  # True if Sneak Attack damage was added


def can_sneak_attack(
    attacker: Character, weapon: Weapon, advantage: bool, disadvantage: bool
) -> bool:
    """Sneak Attack needs the feature, a finesse weapon, and advantage that isn't cancelled."""
    return (
        attacker.sneak_attack_dice > 0
        and weapon.finesse
        and advantage
        and not disadvantage
    )


def perform_attack(
    attacker: Character,
    target: Character,
    weapon: Weapon,
    rng=random,
    advantage: bool = False,
    disadvantage: bool = False,
) -> WeaponAttackResult:
    """Attack a target with a weapon and apply any damage.

    Assumes the attacker is proficient with the weapon, and that this is the
    attacker's only attack this turn (Sneak Attack is once per turn).
    """
    # Proficiency applies to the attack roll but not to damage
    modifier = attacker.ability_modifier(weapon.ability)
    bonus = modifier + attacker.proficiency_bonus
    attack = roll_attack(
        bonus, target.armor_class, rng=rng,
        advantage=advantage, disadvantage=disadvantage,
    )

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
    total = damage.total

    # Sneak Attack: extra d6s, doubled on a critical hit like any damage dice
    sneak = can_sneak_attack(attacker, weapon, advantage, disadvantage)
    if sneak:
        total += roll_damage(
            attacker.sneak_attack_dice, 6, 0, critical=attack.critical, rng=rng
        ).total

    take_damage(target, total)

    # The target is down at 0 HP
    return WeaponAttackResult(
        attack, total, target.hp, target_down=(target.hp == 0), sneak_attack=sneak
    )
