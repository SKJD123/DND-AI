import random
from typing import Callable

from dnd_ai.agent.state import GameState
from dnd_ai.agent.tools import TOOLS, execute_tool

# Any function that takes (messages, tools) and returns an assistant message dict
ChatFn = Callable[[list[dict], list[dict]], dict]

MAX_STEPS = 5
GIVE_UP_REPLY = "The DM pauses, unsure what happens next. Try describing your action again."


def run_turn(
    state: GameState,
    messages: list[dict],
    chat: ChatFn,
    rng=random,
    max_steps: int = MAX_STEPS,
) -> str:
    """Run one player turn and return the DM's text reply.

    The player's message must already be in `messages`. The model may call
    tools several times before it answers. `messages` is updated in place.
    """
    # Cap the steps so a model that keeps calling tools can't loop forever
    for _ in range(max_steps):
        reply = chat(messages, TOOLS)
        messages.append(reply)

        # No tool calls means the model is telling the story: the turn is over
        if not reply["tool_calls"]:
            return reply["content"]

        # Run each requested tool and show the model what really happened
        for tool in reply["tool_calls"]:
            name = tool["function"]["name"]
            result = execute_tool(state, name, tool["function"]["arguments"], rng=rng)
            messages.append({"role": "tool", "content": result, "tool_name": name})

    # The model used every step on tools and never answered
    return GIVE_UP_REPLY
