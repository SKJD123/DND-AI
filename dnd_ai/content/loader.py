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
