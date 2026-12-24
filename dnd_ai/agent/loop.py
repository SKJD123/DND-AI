import json
import random
import re
from typing import Callable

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

    # Cap the steps so a model that keeps calling tools can't loop forever
    for _ in range(max_steps):
        reply = chat(messages, offered)
        messages.append(reply)

        if not reply["tool_calls"]:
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
