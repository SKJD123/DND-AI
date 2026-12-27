"""Rules questions asked out of character: answered without touching the game.

At a real table players say "OOC" or "quick rules question" so the DM knows
it isn't their character acting. Here they start the message with "?".
The answer uses its own short conversation with ONLY the lookup_rule tool,
so the model cannot attack, roll or start combat, no round passes and the
enemies don't act.
"""
import random

from dnd_ai.agent.language import player_language
from dnd_ai.agent.loop import ChatFn, run_turn
from dnd_ai.agent.state import GameState
from dnd_ai.agent.tools import TOOLS

# "？" is the full-width question mark a Chinese keyboard types
RULE_PREFIXES = ("/rule", "?", "？")

RULE_TOOLS = [tool for tool in TOOLS if tool["function"]["name"] == "lookup_rule"]

RULES_PROMPT = (
    "You answer a player's question about the D&D 5e rules, out of character. "
    "Always call lookup_rule first and answer only from its results, citing the "
    "page like (SRD p.182). If it finds nothing relevant, say the SRD doesn't "
    "cover it. Never describe anything happening in the game. "
    "Reply in {language}, in 2-4 sentences."
)


# Typed around the whole message, a quote hid the "?": '"? 法术位怎么恢复"'
# went to the DM as an in-character action
QUOTES = "\"'“”‘’「」『』"


def unquote(text: str) -> str:
    """The message without surrounding spaces and quote marks."""
    return text.strip().strip(QUOTES).strip()


def is_rule_question(text: str) -> bool:
    """Does the message start with a rules-question marker, quoted or not?"""
    return unquote(text).startswith(RULE_PREFIXES)


def strip_rule_prefix(text: str) -> str:
    """The question without its marker: "？擒抱怎么算" -> "擒抱怎么算"."""
    text = unquote(text)
    for prefix in RULE_PREFIXES:  # "/rule" is checked before "?"
        if text.startswith(prefix):
            return text[len(prefix):].strip()
    return text


def answer_rule_question(state: GameState, question: str, chat: ChatFn,
                         rng=random) -> tuple[str, list[dict]]:
    """Answer a rules question; returns the reply and its own short transcript.

    The story's message history is not touched, so the DM's next turn
    carries on as if the question had been asked away from the table.
    """
    question_message = {"role": "user", "content": question}
    language = player_language([question_message])
    messages = [
        {"role": "system", "content": RULES_PROMPT.format(language=language)},
        question_message,
    ]
    reply = run_turn(state, messages, chat, rng=rng, tools=RULE_TOOLS,
                     retry_fake_calls=False)
    return reply, messages
