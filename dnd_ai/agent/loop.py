import json
import random
import re
from typing import Callable

from dnd_ai.agent.language import CHINESE, ITEM_LOCAL_NAMES, SPELL_LOCAL_NAMES, player_language
from dnd_ai.agent.state import GameState
from dnd_ai.agent.tools import TOOLS, execute_tool

# Any function that takes (messages, tools) and returns an assistant message dict
ChatFn = Callable[[list[dict], list[dict]], dict]

MAX_STEPS = 5
GIVE_UP_REPLY = "The DM pauses, unsure what happens next. Try describing your action again."
FAKE_CALL_CORRECTION = (
    "You wrote a tool call as plain text, so nothing happened in the game. "
    "Either call the tool through the tool-calling interface, or reply with "
    "story only. Do not write tool names or arguments in your reply."
)
# After reading English tool results, a reply to a Chinese player came out in
# English (2 of 2 successful spells in the eval)
LANGUAGE_CORRECTION = "Write it in {language} only (the player writes in {language})."


# A Chinese player wrote "我对哥布林战士放火焰箭" and the DM carried on in the
# same voice: "我用火焰箭击中了哥布林战士" (2 of 2 Chinese spells in the eval)
VOICE_CORRECTION = (
    "It speaks as the player ('I' / 我); speak to the player as 'you' (你) instead."
)
# A rewrite is its own small call: no history, no tools, just the text and the
# fixes. Asked inside the conversation, the model wrote the NEXT moment
# instead ("你迅速后退一步……举起匕首"): the spell itself was gone and the
# player got actions they never took. Here copying the text is the point
REWRITE_PROMPT = (
    "You fix one reply that a Dungeon Master wrote to a player. Change only "
    "this: {fixes} Keep every event, name and outcome exactly as it is; add "
    "nothing and drop nothing. Reply with the fixed text only."
)


def glossary(state: GameState) -> str:
    """The game's names in both languages, for a rewrite that translates.

    An English draft called 火焰箭 a "fiery arrow", and the Chinese rewrite
    turned that into "燃烧的箭矢"; one goblin's "they" became "他们". A name
    translated twice drifts, so the rewrite is told the real ones.
    """
    pairs = [f"{name} = {SPELL_LOCAL_NAMES[name]}" for name in state.player.known_spells
             if name in SPELL_LOCAL_NAMES]
    for alias, real in state.enemy_aliases.items():
        if CHINESE.search(alias) and not any(pair.startswith(real + " =") for pair in pairs):
            # "they" for one goblin still came back as 它们: say it plainly
            pairs.append(f"{real} = {alias} (one creature: it / 它, never 它们)")
    for item in state.inventory.items:
        if item in ITEM_LOCAL_NAMES:
            pairs.append(f"{item} = {ITEM_LOCAL_NAMES[item]}")
    if not pairs:
        return ""
    return ("Names, whatever English words the text uses for them: "
            + "; ".join(pairs) + ".")
# Quoted speech may say "I": a goblin shouting "我要杀了你" is fine
QUOTED = re.compile(r"“[^”]*”|\"[^\"]*\"|「[^」]*」|‘[^’]*’")


def speaks_as_player(reply: str) -> bool:
    """Does the DM write as the player - 我 in Chinese, a sentence opening with "I"?"""
    outside = QUOTED.sub("", reply)
    if CHINESE.search(outside):
        return "我" in outside
    return bool(re.search(r"(^|[.!?]\s+)I\s", outside))


NAMES_CORRECTION = "Use the Chinese names below instead of these English ones: {names}."


def untranslated_names(reply: str, language: str, state: GameState) -> list[str]:
    """The game's English names left inside a Chinese reply ("站着一个 Goblin Warrior")."""
    if language != "Chinese" or not CHINESE.search(reply):
        return []
    names = [*state.enemies, *state.player.known_spells, *state.inventory.items]
    return [name for name in names if name.lower() in reply.lower()]


def rewrite_reply(chat: ChatFn, text: str, fixes: list[str], names: str = "") -> str:
    """The same reply with only the given fixes; the original if the rewrite comes back empty."""
    system = REWRITE_PROMPT.format(fixes=" ".join(fixes))
    if names:
        system += " " + names
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": text}]
    fixed = chat(messages, [])["content"].strip()
    return fixed or text


def wrong_language(reply: str, language: str) -> bool:
    """A Chinese player got no Chinese at all, or an English player got Chinese."""
    has_chinese = bool(CHINESE.search(reply))
    return has_chinese != (language == "Chinese")


def written_not_possible(reply: str) -> str | None:
    """The reason, if the reply is a not_possible call written as text; else None.

    The model never called not_possible for real (0 of 12 in the eval): it
    wrote "not_possible" as a heading, then a good reason underneath. Rather
    than hope it learns, the code accepts exactly that form - and only that:
    the name must open the reply, so a story that mentions it doesn't count.
    """
    text = reply.strip()
    if not text.lower().startswith("not_possible"):
        return None
    # "not_possible." once left the player reading "You can't do that: . You..."
    reason = text[len("not_possible"):].lstrip(" \n:：-*`().。,，").rstrip()
    return reason.replace("*", "")


def looks_like_fake_tool_call(text: str) -> bool:
    """Spot a reply that writes a tool call as text instead of making one.

    e.g. 'roll_check skill="stealth"', 'attack(target=Goblin)' or 'Start combat.'
    """
    lowered = text.lower()
    for tool in TOOLS:
        name = tool["function"]["name"]
        # A name followed by "(" looks like a function call, even for "attack"
        if re.search(rf"\b{name}\s*\(", lowered):
            return True
        # Names like roll_check never appear in a normal story, with or without "_"
        if "_" in name and re.search(rf"\b({name}|{name.replace('_', ' ')})\b", lowered):
            return True
        # Argument names followed by "=" look like code, e.g. skill="stealth"
        for argument in tool["function"]["parameters"].get("properties", {}):
            if re.search(rf"\b{argument}\s*=", lowered):
                return True
    return False


def run_turn(
    state: GameState,
    messages: list[dict],
    chat: ChatFn,
    rng=random,
    max_steps: int = MAX_STEPS,
    retry_fake_calls: bool = True,
    tools: list[dict] | None = None,
) -> str:
    """Run one player turn and return the DM's text reply.

    The player's message must already be in `messages`. The model may call
    tools several times before it answers. `messages` is updated in place.
    `tools` limits what the model may do (default: every game tool).
    """
    offered = TOOLS if tools is None else tools
    allowed = {tool["function"]["name"] for tool in offered}
    retried = False

    # What the player said this turn: some rules check the DM against it
    # (cast_spell: only a spell the player named)
    state.player_words = next(
        (m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    state.refusal = None
    state.action_used = ""

    # Cap the steps so a model that keeps calling tools can't loop forever
    for _ in range(max_steps):
        reply = chat(messages, offered)
        messages.append(reply)

        if not reply["tool_calls"]:
            # not_possible written as text: run it as the call it meant to be
            reason = written_not_possible(reply["content"])
            if reason is not None and "not_possible" in allowed:
                result = execute_tool(state, "not_possible", {"reason": reason}, rng=rng)
                messages.append({"role": "tool", "content": result,
                                 "tool_name": "not_possible", "from_text": True})
                return reason

            # Wrong language or wrong voice: rewritten once, in a separate call
            # with no tools (a rewrite inside the turn once took a second
            # action). Both problems in one reply get one rewrite
            language = player_language(messages)
            content = reply["content"]
            fixes = []
            if content.strip() and wrong_language(content, language):
                wanted = "Simplified Chinese" if language == "Chinese" else language
                fixes.append(LANGUAGE_CORRECTION.format(language=wanted))
            if content.strip() and speaks_as_player(content):
                fixes.append(VOICE_CORRECTION)
            left = untranslated_names(content, language, state)
            if left:
                fixes.append(NAMES_CORRECTION.format(names=", ".join(left)))
            if fixes:
                fixed = rewrite_reply(chat, content, fixes, glossary(state))
                # The history keeps the fixed text (what the player read) and the original
                messages[-1] = {**reply, "content": fixed, "rewritten_from": content}
                return fixed

            # A tool call written as text did nothing, so ask once more properly
            if (retry_fake_calls and not retried
                    and looks_like_fake_tool_call(reply["content"])):
                retried = True
                messages.append({"role": "system", "content": FAKE_CALL_CORRECTION})
                continue

            # No tool calls means the model is telling the story: the turn is over
            return reply["content"]

        # Run each requested tool and show the model what really happened
        for tool in reply["tool_calls"]:
            name = tool["function"]["name"]
            # A model can still name a tool it wasn't given; offering a menu
            # is not enough, the code must refuse what isn't on it
            if name not in allowed:
                result = json.dumps({"error": f"{name} is not available now. "
                                              f"Use only: {sorted(allowed)}"},
                                    ensure_ascii=False)
            else:
                result = execute_tool(state, name, tool["function"]["arguments"], rng=rng)
            messages.append({"role": "tool", "content": result, "tool_name": name})

    # The model used every step on tools and never answered
    return GIVE_UP_REPLY
