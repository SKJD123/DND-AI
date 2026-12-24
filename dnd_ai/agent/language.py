"""Which language the player is writing in, so every reply can match it."""
import re

# CJK Unified Ideographs: any Chinese character
CHINESE = re.compile(r"[\u4e00-\u9fff]")


def player_language(messages: list[dict]) -> str:
    """"Chinese" if the player's latest message has Chinese in it, else "English"."""
    for message in reversed(messages):
        if message["role"] == "user":
            return "Chinese" if CHINESE.search(message["content"]) else "English"
    return "English"
