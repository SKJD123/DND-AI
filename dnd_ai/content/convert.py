"""Turn Open5e records into rows for our tables.

Open5e's records are large and nested. A converter keeps what the game needs,
in the shape our code expects, so the rest of the project never depends on
Open5e's field names: another source only needs another converter.
"""


def local_key(key: str) -> str:
    """Drop Open5e's document prefix: "srd-2024_goblin-warrior" -> "goblin-warrior"."""
    return key.split("_", 1)[1] if "_" in key else key


def parse_dice(dice: str) -> tuple[int, int, int]:
    """Dice text -> (count, sides, bonus). Raises ValueError for anything else.

    "8d6" -> (8, 6, 0)      "1d4 + 1" -> (1, 4, 1)      "1" -> (0, 0, 1)

    The real data has all three forms (Magic Missile is "1d4 + 1", a Blowgun
    does a flat "1"), and the rules engine needs plain numbers, so dice text
    must be checked before it reaches it.
    """
    # Every way bad text can fail (no "d", empty parts, not a number) raises
    # ValueError somewhere inside the try; one except turns them all into the
    # same clear message
    data = dice.replace(" ", "").lower()
    bonus = 0
    try:
        if "+" in data:
            bonus = int(data.split("+")[1])
            data = data.split("+")[0]
        if data.isnumeric():
            bonus = int(data)
            return (0, 0, bonus)
        number, dice_size = data.split("d")
        return (int(number), int(dice_size), bonus)
    except ValueError:
        raise ValueError(f"Bad dice: {dice!r}") from None



def attack_summary(attack: dict) -> dict:
    """One attack from a monster's action, flattened.

    {"to_hit_mod": 4, "damage_die_count": 1, "damage_die_type": "D6", ...}
    -> {"name": "Scimitar attack", "to_hit": 4, "damage_dice": "1d6", ...}
    """
    # No dice at all (None), or none to roll (0: the Octopus's tentacles deal
    # a flat 1): there are no damage dice, only the bonus. "not count" covers both
    count = attack["damage_die_count"]
    if not count:
        damage_dice = None
    else:
        sides = attack["damage_die_type"][1:]  # "D6" -> "6"
        damage_dice = f"{count}d{sides}"

    # Keep only the damage type's key: our format is a plain string
    damage_type = attack["damage_type"]

    return {
        "name": attack["name"],
        "to_hit": attack["to_hit_mod"],
        "damage_dice": damage_dice,
        "damage_bonus": attack["damage_bonus"] or 0,  # None -> 0
        "damage_type": damage_type["key"] if damage_type else None,
        "reach": attack["reach"],
        "range": attack["range"],
    }


def monster_row(raw: dict, pack: str) -> dict:
    """An Open5e creature -> a row for the monsters table."""
    return {
        "pack": pack,
        "key": local_key(raw["key"]),
        "name": raw["name"],
        "challenge_rating": raw["challenge_rating"],
        "armor_class": raw["armor_class"],
        "hit_points": raw["hit_points"],
        "data": {
            "ability_scores": raw["ability_scores"],
            "initiative_bonus": raw["initiative_bonus"],
            # Two "for"s in one comprehension flatten actions -> attacks; an
            # action with no attacks (e.g. Multiattack) just adds nothing
            "attacks": [attack_summary(attack) for action in raw["actions"] for attack in action["attacks"]],
            "actions": [{"name": a["name"], "desc": a["desc"]} for a in raw["actions"]],
        },
    }


def spell_row(raw: dict, pack: str) -> dict:
    """An Open5e spell -> a row for the spells table."""
    # Higher-level casting: {"slot_level_4": "9d6"} -> {4: "9d6"} (JSON makes keys strings)
    upcast = {
        int(option["type"].removeprefix("slot_level_")): option["damage_roll"]
        for option in raw["casting_options"]
        if option["type"].startswith("slot_level_") and option["damage_roll"]
    }
    return {
        "pack": pack,
        "key": local_key(raw["key"]),
        "name": raw["name"],
        "level": raw["level"],
        "school": raw["school"]["key"],
        "saving_throw": raw["saving_throw_ability"] or None,  # "" means no save
        "attack_roll": int(raw["attack_roll"]),
        "dice": raw["damage_roll"] or None,  # healing spells keep their dice here too
        "concentration": int(bool(raw["concentration"])),
        "data": {
            "desc": raw["desc"],
            "higher_level": raw["higher_level"],
            "damage_types": raw["damage_types"],
            "range": raw["range_text"],
            "casting_time": raw["casting_time"],
            "duration": raw["duration"],
            "area": {"shape": raw["shape_type"], "size": raw["shape_size"]},
            "classes": [c["name"] for c in raw["classes"]],
            "upcast_dice": upcast,
        },
    }


def weapon_row(raw: dict, pack: str) -> dict:
    """An Open5e weapon -> a row for the weapons table."""
    properties = [p["property"] for p in raw["properties"]]
    return {
        "pack": pack,
        "key": local_key(raw["key"]),
        "name": raw["name"],
        "damage_dice": raw["damage_dice"],
        "damage_type": raw["damage_type"]["key"],
        "data": {
            # Weapon Mastery (2024 rules) comes as a property of type "Mastery"
            "properties": [p["name"] for p in properties if p["type"] != "Mastery"],
            "mastery": next((p["name"] for p in properties if p["type"] == "Mastery"), None),
            "simple": raw["is_simple"],
            "range": raw["range"] or None,
            "long_range": raw["long_range"] or None,
        },
    }
