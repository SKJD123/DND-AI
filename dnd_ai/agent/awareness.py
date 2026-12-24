"""Does an enemy notice the player? Checked after every turn outside combat.

Being spotted starts a fight however it happens: a failed stealth check,
walking in openly, making noise, talking to the goblin. Only the failed check
is a number the code can see; the rest is a judgement about the story. So the
judgement is asked of the model in a short, focused question, and the code
keeps the rules: a hidden player can't be noticed, and a broken answer counts
as "not noticed" rather than starting a fight by accident.
"""
from dnd_ai.agent.loop import ChatFn
from dnd_ai.agent.state import GameState

# Two choices without arguments, like the enemy's attack / flee menu
AWARENESS_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "notice",
            "description": "The enemy has seen or heard the player and turns hostile.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "unaware",
            "description": "The enemy has not noticed the player.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

AWARENESS_PROMPT = (
    "You decide whether {name}, an enemy in a fantasy adventure, notices the "
    "player after their action. Call exactly one tool. {name} notices the player "
    "if they are in plain sight nearby, make noise, talk to it, or come close "
    "without hiding. It stays unaware of a player who keeps out of sight, or who "
    "is far away and quiet. Do not write any text."
)


def enemy_notices(state: GameState, name: str, action: str, outcome: str,
                  chat: ChatFn) -> bool:
    """Ask the model whether one enemy noticed the player's last action."""
    # A rule, not a judgement: a hidden player can't be seen
    if state.player_hidden:
        return False

    messages = [
        {"role": "system", "content": AWARENESS_PROMPT.format(name=name)},
        {"role": "user", "content": f"Player's action: {action}\nWhat happened: {outcome}"},
    ]
    reply = chat(messages, AWARENESS_TOOLS)

    # Anything but a clear "notice" call counts as unaware: a broken answer
    # should not start a fight the story never set up
    calls = reply["tool_calls"]
    return bool(calls) and calls[0]["function"]["name"] == "notice"
