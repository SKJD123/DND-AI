"""Does a narration say a hit or a miss? Asked of an LLM, offline and in play.

The enemy-attack judge was validated on 286 hand- and auto-labelled
narrations (evals/judge_eval.py): 0 hits and misses confused. The game reuses
the same idea as a guardrail on the player's own turn: when the story says
the opposite of what the code rolled, the story is rewritten to match.
"""
import json

from dnd_ai.agent.loop import ChatFn, glossary, rewrite_reply
from dnd_ai.agent.state import GameState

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

# The same question about the player's own attack or spell. NOT validated
# yet like the one above, so the guardrail acts only on a clear contradiction
PLAYER_JUDGE_TOOLS = [
    {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {}}}}
    for name, description in [
        ("says_hit", "The story says the player's attack or spell hit and hurt the enemy."),
        ("says_miss", "The story says it missed, or did the enemy no real harm."),
        ("says_unclear", "The story doesn't make clear whether the enemy was hurt."),
    ]
]

PLAYER_JUDGE_PROMPT = (
    "You read one short piece of a fantasy story, in English or Chinese, about the "
    "player ('you') attacking an enemy with a weapon or a spell. Decide what the "
    "story says happened to the enemy, and call exactly one tool. 'The flames "
    "scorch its arm' is a hit; 'the bolt flies past it' or 'it barely flinches, "
    "unharmed' is a miss. Judge only the words, not what you think should have "
    "happened."
)

LABELS = ("hit", "miss", "unclear")


def llm_says(narration: str, chat: ChatFn, prompt: str = JUDGE_PROMPT,
             tools: list[dict] = JUDGE_TOOLS) -> str:
    """Ask an LLM what the narration says: "hit", "miss" or "unclear"."""
    # The verdict is the tool's name, two levels down in the call; anything off
    # the menu (no call, another tool) is "unclear", never a guess
    messages = [{"role": "system", "content": prompt},
                {"role": "user", "content": narration}]
    reply = chat(messages, tools)
    if reply["tool_calls"]:
        first = reply["tool_calls"][0]["function"]["name"].removeprefix("says_")
        if first in LABELS:
            return first
    return "unclear"


def expected_outcome(turn_messages: list[dict]) -> tuple[str, str] | None:
    """("hit" or "miss", the result's summary) for the turn's attack or spell, if clear.

    None when there is nothing to check: no attack or spell went off, it hit
    no creature, or the target resisted and took nothing (neither a plain hit
    nor a plain miss).
    """
    for message in reversed(turn_messages):
        if message["role"] != "tool" or message.get("tool_name") not in ("attack", "cast_spell"):
            continue
        result = json.loads(message["content"])
        if "error" in result:
            continue
        summary = result.get("summary", "")
        if "no creature is harmed" in summary:
            return None
        if result.get("damage", 0) > 0:
            return "hit", summary
        if result.get("hit") is False or "MISSES" in summary:
            return "miss", summary
        return None
    return None


OUTCOME_CORRECTION = (
    "It contradicts what really happened: {summary} Change the story to match "
    "exactly - a hit hurts the enemy, a miss leaves it untouched."
)


def guard_player_story(state: GameState, chat: ChatFn, judge_chat: ChatFn,
                       turn_messages: list[dict], reply: str) -> str | None:
    """The fixed story if it says the opposite of the code's result, else None.

    Found in play: Burning Hands did 8 damage, and the story said it "did the
    goblin no real harm". "Unclear" is left alone: only a clear contradiction
    is worth an extra rewrite.
    """
    outcome = expected_outcome(turn_messages)
    if outcome is None or not reply.strip():
        return None
    expected, summary = outcome
    says = llm_says(reply, judge_chat, PLAYER_JUDGE_PROMPT, PLAYER_JUDGE_TOOLS)
    if says == "unclear" or says == expected:
        return None
    return rewrite_reply(chat, reply, [OUTCOME_CORRECTION.format(summary=summary)], glossary(state))
