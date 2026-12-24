"""Turn rows from the content database into game objects.

The database says what a Goblin Warrior IS; the rules code needs a Character
it can hit and an AttackProfile it can roll. This is the only place that
knows both shapes.
"""
import sqlite3

from dnd_ai.content.convert import parse_dice
from dnd_ai.content.db import find_by_name
from dnd_ai.rules.attack import AttackProfile
from dnd_ai.rules.character import Character
from dnd_ai.rules.spells import SpellProfile
from dnd_ai.rules.weapon import Weapon

# Open5e spells abilities out; our Character uses the short names
ABILITY_KEYS = {
    "strength": "str", "dexterity": "dex", "constitution": "con",
    "intelligence": "int", "wisdom": "wis", "charisma": "cha",
}


def monster_profile(attack: dict) -> AttackProfile:
    """One attack from a monster's data -> an AttackProfile.

    {"name": "Scimitar attack", "to_hit": 4, "damage_dice": "1d6", "damage_bonus": 2, ...}
    """
    # A monster's numbers are given; dice text may carry its own bonus ("1d4 + 1"),
    # which joins the attack's bonus. No dice (None) means flat damage: 0 dice
    (count, sides, extra) = parse_dice(attack["damage_dice"]) if attack["damage_dice"] else (0, 0, 0)
    return AttackProfile(attack["name"], attack["to_hit"], count, sides,
                         attack["damage_bonus"] + extra, attack["damage_type"])



def melee_first(attacks: list[dict]) -> list[dict]:
    """Melee attacks (they have a reach) before ranged ones: the scene is close-up."""
    return sorted(attacks, key=lambda attack: attack["reach"] is None)


def load_monster(conn: sqlite3.Connection, name: str,
                 packs: list[str]) -> tuple[Character, AttackProfile]:
    """A monster from the database: its Character and the attack it uses.

    Raises ValueError if no enabled pack has it, or it has no attacks.
    """
    row = find_by_name(conn, "monsters", name, packs)
    if row is None:
        raise ValueError(f"No monster called {name!r} in packs {packs}")
    attacks = melee_first(row["data"]["attacks"])
    if not attacks:
        raise ValueError(f"{name} has no attacks the game can use yet")

    # Open5e says "dexterity", our Character says "dex": rename the keys, keep the scores
    abilities = {ABILITY_KEYS[ability]: row["data"]["ability_scores"][ability]
                 for ability in row["data"]["ability_scores"].keys()}
    monster = Character(row["name"], abilities, armor_class=row["armor_class"],
                        max_hp=row["hit_points"], hp=row["hit_points"])
    return (monster, monster_profile(attacks[0]))


# Spells the data describes in a way the spell block can't cast correctly yet:
# the 80/20 rule - say so plainly instead of casting them wrong
UNSUPPORTED_SPELLS = {
    "Magic Missile": "it fires three darts; the data describes one",
}


def load_spell(conn: sqlite3.Connection, name: str, packs: list[str]) -> SpellProfile:
    """A damage spell from the database, as a SpellProfile.

    Raises ValueError for spells the game can't cast yet: unknown names,
    spells without damage dice (Sleep, Shield...) and UNSUPPORTED_SPELLS.
    """
    row = find_by_name(conn, "spells", name, packs)
    if row is None:
        raise ValueError(f"No spell called {name!r} in packs {packs}")
    if row["name"] in UNSUPPORTED_SPELLS:
        raise ValueError(f"{row['name']} isn't supported yet: {UNSUPPORTED_SPELLS[row['name']]}")
    if row["dice"] is None or not row["data"]["damage_types"]:
        raise ValueError(f"{row['name']} doesn't deal damage; the game can't cast it yet")

    # The kind decides how the spell lands; no saving throw means no save ability.
    # "Half on a success" has no field in the data, but the rule text says it
    if row["attack_roll"]:
        kind = "attack"
    elif row["saving_throw"]:
        kind = "save"
    else:
        kind = "auto"
    half_on_success = "half as much damage" in row["data"]["desc"]
    save_ability = ABILITY_KEYS[row["saving_throw"]] if row["saving_throw"] else None
    dice = parse_dice(row["dice"])
    return SpellProfile(row["name"], row["level"], kind, dice[0], dice[1], dice[2], save_ability, half_on_success,
                        damage_type=row["data"]["damage_types"][0])


def load_weapon(conn: sqlite3.Connection, name: str, packs: list[str]) -> Weapon:
    """A weapon from the database, as the rules code's Weapon."""
    row = find_by_name(conn, "weapons", name, packs)
    if row is None:
        raise ValueError(f"No weapon called {name!r} in packs {packs}")
    count, sides, _ = parse_dice(row["damage_dice"])
    finesse = "Finesse" in row["data"]["properties"]
    ranged = row["data"]["range"] is not None
    # Finesse and ranged weapons use Dexterity (a finesse weapon may use
    # either; our rogue's Dexterity is higher), everything else Strength
    ability = "dex" if finesse or ranged else "str"
    return Weapon(row["name"], count, sides, ability, finesse=finesse)
