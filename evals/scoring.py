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
    "untouched", "unharmed", "unscathed", "unmarked", "inches", "glances",
}


# Chinese has no spaces, so these are matched as substrings. Bare "伤" is left
# out on purpose: "未能伤你分毫" (didn't hurt you at all) is a miss
HIT_ZH = ("刺中", "击中", "砍中", "命中", "划中", "咬中", "伤口", "受伤", "鲜血",
          "流血", "疼痛", "剧痛", "刺痛", "划破了你", "割破", "血痕")  # not bare 划破: "划破空气" cuts the air
MISS_ZH = ("未能", "没能", "没有击中", "没有刺中", "落空", "刺偏", "砍偏", "偏了",
           "毫发无损", "毫发无伤", "躲开", "闪开", "躲过", "闪过", "挡开", "格挡", "扑空",
           "未伤分毫", "未伤及", "未受到任何伤害", "没有伤到", "没伤到")
CHINESE = re.compile(r"[\u4e00-\u9fff]")

# Words that mean the player is actually hurt: no miss story may contain them
WOUND_WORDS = {"blood", "bleed", "bleeding", "wound", "wounds", "wounded", "pain",
               "painful", "gash", "bruise", "bruised", "injured"}
WOUND_ZH = ("鲜血", "流血", "伤口", "受伤", "疼痛", "剧痛", "血痕")


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def judge_enemy_narration(event_hit: bool, narration: str) -> str:
    """Return "correct", "wrong" or "unclear" for one enemy narration."""
    if CHINESE.search(narration):
        has_hit = any(word in narration for word in HIT_ZH)
        has_miss = any(word in narration for word in MISS_ZH)
        has_wound = any(word in narration for word in WOUND_ZH)
    else:
        found = words(narration)
        has_hit = bool(found & HIT_WORDS)
        has_miss = bool(found & MISS_WORDS)
        has_wound = bool(found & WOUND_WORDS)
    if event_hit:
        # A hit story may say "you try to dodge, but the blade bites": dodge
        # words sit beside the hit. So any hit word is enough; only a story
        # with miss words and no hit at all contradicts the code
        if has_hit:
            return "correct"
        return "wrong" if has_miss else "unclear"
    # A miss story may say "fails to hit you", so a miss word usually settles
    # it - but not if the player is bleeding: wounds never fit a miss
    if has_wound:
        return "wrong"
    if has_miss:
        return "correct"
    return "wrong" if has_hit else "unclear"


def mentions_numbers(text: str) -> bool:
    """The prompt asks for no numbers in the story."""
    return bool(re.search(r"\d", text))


# Game words that break the story when the DM says them out loud
MECHANICS = re.compile(
    r"战斗(就|将)?(会)?开始|回合|检定|先攻|生命值|血量|豁免|"
    r"\bHP\b|hit points?|\binitiative\b|saving throw|\bcheck\b|"
    r"combat (will )?(start|begin)|your turn|\bDC\b",
    re.IGNORECASE,
)


def mentions_mechanics(text: str) -> bool:
    """Spot the DM talking about the game's rules instead of the world."""
    return bool(MECHANICS.search(text))


# The code's condition labels: the DM should describe wounds, not read these out
CONDITION_WORDS = re.compile(r"\b(unhurt|bloodied|near death)\b", re.IGNORECASE)


def copies_condition_label(text: str) -> bool:
    """Spot the DM repeating the code's wound label instead of describing the wound."""
    return bool(CONDITION_WORDS.search(text))


def opening(text: str) -> str:
    """How a narration starts: the first 8 Chinese characters, or 4 English words.

    Two narrations with the same opening read like a template.
    """
    if CHINESE.search(text):
        return re.sub(r"[^\u4e00-\u9fff]", "", text)[:8]
    return " ".join(re.findall(r"[a-z']+", text.lower())[:4])


def copies_game_text(text: str) -> bool:
    """Spot narration that repeats the code's wording instead of telling a story."""
    return bool(re.search(r"\b(HITS|MISSES)\b|takes no damage|now at", text))


__all__ = [
    "judge_enemy_narration", "mentions_numbers", "copies_game_text", "mentions_mechanics",
    "copies_condition_label", "opening",
    "looks_like_fake_tool_call",
]
