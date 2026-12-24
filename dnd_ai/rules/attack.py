import random
from dataclasses import dataclass, field

from dnd_ai.rules.character import Character
from dnd_ai.rules.combat import AttackResult, roll_attack
from dnd_ai.rules.damage import roll_damage
from dnd_ai.rules.health import take_damage
from dnd_ai.rules.weapon import Weapon


@dataclass(frozen=True)
class AttackProfile:
    """Everything needed to make one attack, whoever makes it.

    A player's attack is worked out from their abilities and weapon; a
    monster's comes straight from its stat block. Either way the same
    resolve_attack rolls it, so a new weapon or monster is just new data.
    """

    name: str  # "Shortsword", "Scimitar attack"
    to_hit: int  # added to the d20
    dice_count: int  # 0 for flat damage (the Octopus's 1)
    dice_sides: int
    damage_bonus: int
    damage_type: str | None = None  # "slashing"


@dataclass
class WeaponAttackResult:
    """Outcome of a full weapon attack, including damage."""

    attack: AttackResult
    damage: int
    target_hp: int
    target_down: bool
    sneak_attack: bool = False  # True if Sneak Attack damage was added
    damage_rolls: list[int] = field(default_factory=list)  # every damage die, for open dice


def resolve_attack(
    profile: AttackProfile,
    target: Character,
    rng=random,
    advantage: bool = False,
    disadvantage: bool = False,
) -> WeaponAttackResult:
    """Roll one attack against a target's AC and apply the damage if it hits."""
    # rng goes to BOTH rolls, the d20 and the damage, or tests can't fix the dice.
    # take_damage changes target.hp itself; its return value isn't needed here
    attack = roll_attack(profile.to_hit, target.armor_class, advantage=advantage, disadvantage=disadvantage, rng=rng)
    if not attack.hit:
        return WeaponAttackResult(attack, 0, target.hp, target_down=False)
    damage = roll_damage(profile.dice_count, profile.dice_sides, profile.damage_bonus, critical=attack.critical, rng=rng)
    take_damage(target, damage.total)
    return WeaponAttackResult(attack, damage.total, target.hp, target.hp == 0,
                              damage_rolls=damage.rolls)


def weapon_profile(attacker: Character, weapon: Weapon) -> AttackProfile:
    """A character's attack with a weapon, as an AttackProfile.

    to-hit = ability modifier + proficiency bonus; damage bonus = ability modifier.
    """
    # A player's numbers are worked out: ability modifier (+ proficiency to hit)
    modifier = attacker.ability_modifier(weapon.ability)
    return AttackProfile(weapon.name, modifier + attacker.proficiency_bonus, weapon.dice_count, weapon.dice_sides,
                         modifier)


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
    rolls = list(damage.rolls)

    # Sneak Attack: extra d6s, doubled on a critical hit like any damage dice
    sneak = can_sneak_attack(attacker, weapon, advantage, disadvantage)
    if sneak:
        extra = roll_damage(
            attacker.sneak_attack_dice, 6, 0, critical=attack.critical, rng=rng
        )
        total += extra.total
        rolls += extra.rolls

    take_damage(target, total)

    # The target is down at 0 HP
    return WeaponAttackResult(
        attack, total, target.hp, target_down=(target.hp == 0), sneak_attack=sneak,
        damage_rolls=rolls,
    )
