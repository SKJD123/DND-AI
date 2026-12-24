"""Casting damage spells: one block that handles all three kinds.

    attack - the caster rolls a spell attack against AC   (Fire Bolt)
    save   - the target rolls a saving throw against a DC (Burning Hands)
    auto   - it simply hits                               (no roll at all)

What a spell does comes from the content database as a SpellProfile; this
code only knows the three kinds, not any spell by name.
"""
import random
from dataclasses import dataclass, field

from dnd_ai.rules.attack import AttackProfile, resolve_attack
from dnd_ai.rules.character import Character
from dnd_ai.rules.combat import AttackResult
from dnd_ai.rules.damage import roll_damage
from dnd_ai.rules.health import take_damage
from dnd_ai.rules.saves import SaveResult, roll_save


@dataclass(frozen=True)
class SpellProfile:
    name: str
    level: int  # 0 = cantrip: no spell slot needed
    kind: str  # "attack", "save" or "auto"
    dice_count: int
    dice_sides: int
    bonus: int  # Magic Missile's "+ 1" would go here
    save_ability: str | None = None  # "dex", for kind "save"
    half_on_success: bool = False  # Burning Hands: yes; Sacred Flame: no damage at all
    damage_type: str | None = None


@dataclass
class SpellResult:
    damage: int
    target_hp: int
    target_down: bool
    attack: AttackResult | None = None  # kind "attack"
    save: SaveResult | None = None  # kind "save"
    damage_rolls: list[int] = field(default_factory=list)


def spell_save_dc(caster: Character) -> int:
    """8 + proficiency bonus + spellcasting modifier (a level 1 wizard with Int 16: 13)."""
    return 8 + caster.proficiency_bonus + caster.ability_modifier(caster.spellcasting_ability)


def spell_attack_bonus(caster: Character) -> int:
    """Proficiency bonus + spellcasting modifier (the same wizard: +5)."""
    return caster.proficiency_bonus + caster.ability_modifier(caster.spellcasting_ability)


def resolve_spell(spell: SpellProfile, caster: Character, target: Character,
                  rng=random) -> SpellResult:
    """Cast a damage spell at one target and apply the damage."""
    if spell.kind == "attack":
        # A spell attack is an attack roll: reuse the attack block as it is
        profile = AttackProfile(spell.name, spell_attack_bonus(caster), spell.dice_count,
                                spell.dice_sides, spell.bonus, spell.damage_type)
        result = resolve_attack(profile, target, rng=rng)
        return SpellResult(result.damage, result.target_hp, result.target_down,
                           attack=result.attack, damage_rolls=result.damage_rolls)

    if spell.kind == "save":
        # The damage is rolled once either way; `amount` is what the target
        # really takes, and that is what gets reported, so the DM can't
        # narrate damage a successful save prevented
        save = roll_save(target, spell.save_ability, spell_save_dc(caster), rng=rng)
        damage = roll_damage(spell.dice_count, spell.dice_sides, spell.bonus, rng=rng)
        amount = damage.total
        if not save.success:
            take_damage(target, amount)
        elif spell.half_on_success:
            amount = amount // 2
            take_damage(target, amount)
        else:
            amount = 0
        return SpellResult(amount, target.hp, target.hp == 0, save=save, damage_rolls=damage.rolls)

    # "auto": no roll decides it, the damage just lands
    damage = roll_damage(spell.dice_count, spell.dice_sides, spell.bonus, rng=rng)
    take_damage(target, damage.total)
    return SpellResult(damage.total, target.hp, target.hp == 0, damage_rolls=damage.rolls)
