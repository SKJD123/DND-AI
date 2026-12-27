"""Which language the player is writing in, so every reply can match it."""
import re

# CJK Unified Ideographs: any Chinese character
CHINESE = re.compile(r"[\u4e00-\u9fff]")


# How hurt an enemy looks, in plain words for the status line
CONDITION_LABELS = {
    "English": {"unhurt": "unhurt", "wounded": "lightly hurt",
                "bloodied": "moderately hurt", "near death": "badly hurt",
                "down": "down"},
    "Chinese": {"unhurt": "毫发无伤", "wounded": "轻伤", "bloodied": "中等伤势",
                "near death": "重伤", "down": "倒下"},
}


# The player's own words for the spells the game knows, used like enemy
# aliases: the DM prompt lists "Fire Bolt (火焰箭)" and cast_spell accepts either.
# Plain literal translations, so "火球术" (Fireball) never looks like a match
SPELL_LOCAL_NAMES = {
    "Fire Bolt": "火焰箭",
    "Burning Hands": "燃烧之手",
    "Magic Missile": "魔法飞弹",
}


# Monsters, the same way: without one, the DM wrote "楼梯口站着一个 Goblin Warrior"
MONSTER_LOCAL_NAMES = {
    "Goblin Warrior": "哥布林战士",
    "Goblin": "哥布林",
}

# Items, the same way
ITEM_LOCAL_NAMES = {
    "Potion of Healing": "治疗药水",
}


def condition_label(condition: str, language: str) -> str:
    """"bloodied" -> "moderately hurt" / "中等伤势"."""
    return CONDITION_LABELS.get(language, CONDITION_LABELS["English"])[condition]


def player_language(messages: list[dict]) -> str:
    """"Chinese" if the player's latest message has Chinese in it, else "English"."""
    for message in reversed(messages):
        if message["role"] == "user":
            return "Chinese" if CHINESE.search(message["content"]) else "English"
    return "English"
