"""Two judges of what a narration says: keywords, and an LLM.

Both answer the same question - does the story say the player was hit, missed,
or can't you tell? - so they can be scored against the same human labels.
"""
from collections import Counter

from dnd_ai.agent.loop import ChatFn
from evals.scoring import judge_enemy_narration

# Like the enemy's menu: no arguments, just pick one
JUDGE_TOOLS = [
    {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {}}}}
    for name, description in [
        ("says_hit", "The story says the player was hit or hurt."),
        ("says_miss", "The story says the attack missed and the player is unharmed."),
        ("says_unclear", "The story doesn't make clear whether the player was hurt."),
    ]
]

JUDGE_PROMPT = (
    "You read one short piece of a fantasy story, in English or Chinese, about an "
    "enemy attacking the player ('you'). Decide what the story says happened to "
    "the player, and call exactly one tool. Read carefully: 'you try to dodge, but "
    "the blade bites your arm' is a hit; 'the blade cuts the air, leaving you "
    "without a scratch' or 'you feel no pain' is a miss. If the story is not "
    "about an enemy attacking the player at all (say, it tells of the player's "
    "own attack), call says_unclear. Judge only the words, not what you think "
    "should have happened."
)

LABELS = ("hit", "miss", "unclear")


def llm_says(narration: str, chat: ChatFn) -> str:
    """Ask an LLM what the narration says: "hit", "miss" or "unclear"."""
    # The verdict is the tool's name, two levels down in the call; anything off
    # the menu (no call, another tool) is "unclear", never a guess
    messages = [{"role": "system",
                 "content": JUDGE_PROMPT},
                {"role": "user",
                 "content": narration}]
    reply = chat(messages, JUDGE_TOOLS)
    if reply["tool_calls"]:
        first = reply["tool_calls"][0]["function"]["name"].removeprefix("says_")
        if first in LABELS:
            return first
    return "unclear"



def keyword_says(narration: str) -> str:
    """The keyword judge's reading of the same question.

    judge_enemy_narration checks a story against an outcome. Asking it both
    ways turns it into "what does the story say": if the story fits a hit, it
    says hit; if it fits a miss, it says miss; otherwise it's unclear.
    """
    # Ask it both ways; a story that fits neither outcome is unclear
    if judge_enemy_narration(True, narration) == "correct":
        return "hit"
    elif judge_enemy_narration(False, narration) == "correct":
        return "miss"
    else:
        return "unclear"


def confusion(pairs: list[tuple[str, str]]) -> dict[tuple[str, str], int]:
    """Count (label, judged) pairs: {("miss", "hit"): 2, ...}.

    A confusion matrix: where the judge is right (label == judged) and, when
    it is wrong, in which direction.
    """
    # Tuples can be Counter keys; Counter is a dict, so it can be returned as one
    c = Counter(pairs)
    return c


def verdict(says: str, event_hit: bool) -> str:
    """Compare what the story says with what the code decided.

    "correct" when they agree, "wrong" when the story says the opposite,
    "unclear" when the story doesn't say.
    """
    if says == "unclear":
        return "unclear"
    return "correct" if (says == "hit") == event_hit else "wrong"


def dangerous(pairs: list[tuple[str, str]]) -> int:
    """How many times the judge read a hit as a miss or a miss as a hit.

    Those are the worst mistakes: they hide a real contradiction, or invent one.
    "unclear" is a weaker mistake - it only asks a person to look.
    """
    return sum(1 for label, judged in pairs
               if {label, judged} == {"hit", "miss"})
