from dnd_ai.agent.loop import ChatFn
from dnd_ai.agent.state import GameState
from dnd_ai.rules.character import Character

# The only actions an enemy may choose. Neither needs arguments: the code
# already knows who the enemy is and who it targets.
ENEMY_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "attack",
            "description": "Attack the player with your weapon.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "flee",
            "description": (
                "Run away and leave the fight for good. "
                "Only possible when you are badly hurt."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

ENEMY_PROMPT = (
    "You control {name}, an enemy in a fantasy fight against the player. "
    "Choose {name}'s next action by calling exactly one tool. "
    "Goblins are cowardly: when badly hurt they often run. Do not write any text."
)

FALLBACK_ACTION = "attack"


def can_flee(enemy: Character) -> bool:
    """A rule, not a choice: only an enemy at half HP or less can flee."""
    return enemy.hp <= enemy.max_hp // 2


def describe_situation(state: GameState, name: str) -> str:
    """The facts the model needs to choose, and nothing else."""
    enemy, player = state.enemies[name], state.player
    return (
        f"{name}: {enemy.hp}/{enemy.max_hp} HP. "
        f"{player.name}: {player.hp}/{player.max_hp} HP. "
        f"{name} {'can' if can_flee(enemy) else 'cannot'} flee."
    )


def choose_enemy_action(state: GameState, name: str, chat: ChatFn) -> str:
    """Ask the model what one enemy does. Always returns an allowed action.

    The model chooses; the code checks the choice and falls back to an attack.
    """
    # A short, focused prompt, like the narrator's
    messages = [
        {"role": "system", "content": ENEMY_PROMPT.format(name=name)},
        {"role": "user", "content": describe_situation(state, name)},
    ]
    reply = chat(messages, ENEMY_TOOLS)

    # Text instead of a tool call is not a choice
    if not reply["tool_calls"]:
        return FALLBACK_ACTION

    # Only actions on the enemy menu are allowed
    action = reply["tool_calls"][0]["function"]["name"]
    if action not in ("attack", "flee"):
        return FALLBACK_ACTION

    # Fleeing is a rule: the model can choose it, but the code checks it
    if action == "flee" and not can_flee(state.enemies[name]):
        return FALLBACK_ACTION

    return action
