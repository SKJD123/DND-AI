"""Simple, rule-based checks for the AI DM's narration.

These are keyword heuristics, not a perfect judge: always read a sample of the
saved transcripts by hand to confirm the numbers mean what you think.
"""
import re

from dnd_ai.agent.loop import looks_like_fake_tool_call

HIT_WORDS = {
    "hit", "hits", "strike", "strikes", "struck", "slash", "slashes", "slashed",
    "cut", "cuts", "wound", "wounds", "wounded", "pain", "painful", "blood",
    "bleed", "bleeding", "bites", "connect", "connects", "connected", "graze",
    "grazes", "grazed", "stab", "stabs", "stabbed", "gash", "sting", "stings",
    "hurt", "hurts", "injured", "lands", "landed", "bruise", "bruised", "slices",
}
MISS_WORDS = {
    "miss", "misses", "missed", "missing", "dodge", "dodges", "dodged", "parry",
    "parries", "parried", "deflect", "deflects", "deflected", "sidestep",
    "sidesteps", "sidestepped", "duck", "ducks", "ducked", "whiff", "whiffs",
    "wide", "past", "fail", "fails", "failed", "harmlessly", "evade", "evades",
    "evaded", "avoid", "avoids", "avoided", "block", "blocks", "blocked",
    "untouched", "unharmed",
}


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def judge_enemy_narration(event_hit: bool, narration: str) -> str:
    """Return "correct", "wrong" or "unclear" for one enemy narration."""
    found = words(narration)
    has_hit = bool(found & HIT_WORDS)
    has_miss = bool(found & MISS_WORDS)
    if event_hit:
        # A hit must sound like a hit and never like a miss
        if has_miss:
            return "wrong"
        return "correct" if has_hit else "unclear"
    # A miss story may say "fails to hit you", so any miss word is enough
    if has_miss:
        return "correct"
    return "wrong" if has_hit else "unclear"


def mentions_numbers(text: str) -> bool:
    """The prompt asks for no numbers in the story."""
    return bool(re.search(r"\d", text))


def copies_game_text(text: str) -> bool:
    """Spot narration that repeats the code's wording instead of telling a story."""
    return bool(re.search(r"\b(HITS|MISSES)\b|takes no damage|now at", text))


__all__ = [
    "judge_enemy_narration", "mentions_numbers", "copies_game_text",
    "looks_like_fake_tool_call",
]
