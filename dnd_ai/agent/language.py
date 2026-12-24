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


def condition_label(condition: str, language: str) -> str:
    """"bloodied" -> "moderately hurt" / "中等伤势"."""
    return CONDITION_LABELS.get(language, CONDITION_LABELS["English"])[condition]


def player_language(messages: list[dict]) -> str:
    """"Chinese" if the player's latest message has Chinese in it, else "English"."""
    for message in reversed(messages):
        if message["role"] == "user":
            return "Chinese" if CHINESE.search(message["content"]) else "English"
    return "English"
