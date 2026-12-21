import json
import random
from dataclasses import asdict

from dnd_ai.agent.initiative import HIDE_DC, begin_combat
from dnd_ai.agent.state import GameState
from dnd_ai.rules.attack import perform_attack
from dnd_ai.rules.checks import SKILL_ABILITY, roll_check
from dnd_ai.rules.inventory import HEALING_ITEMS, use_item

# The menu the LLM sees: one schema per tool
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "roll_check",
            "description": (
                "Roll a skill check for the player when an action's outcome is "
                "uncertain. Never invent a result yourself."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "skill": {"type": "string", "enum": sorted(SKILL_ABILITY)},
                    "dc": {
                        "type": "integer",
                        "description": "5 easy, 10 medium, 15 hard, 20 very hard",
                    },
                },
                "required": ["skill", "dc"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "attack",
            "description": "The player attacks an enemy with their weapon.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "The enemy's name"},
                },
                "required": ["target"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "use_item",
            "description": "The player uses a healing item from their inventory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "item": {"type": "string", "enum": sorted(HEALING_ITEMS)},
                },
                "required": ["item"],
            },
        },
    },
]


TOOLS.append(
    {
        "type": "function",
        "function": {
            "name": "start_combat",
            "description": (
                "Start combat when enemies notice the player and become hostile, "
                "e.g. after a failed stealth check. Enemies then act every round."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    }
)


# Each handler takes the game state, the model's arguments and the dice,
# and returns a plain dict that can be turned into JSON.
def handle_roll_check(state: GameState, args: dict, rng) -> dict:
    result = roll_check(state.player, args["skill"], args["dc"], rng=rng)
    output = asdict(result)

    # Hiding is a rule: only a stealth total of HIDE_DC or more counts,
    # whatever DC the model chose for the check
    if args["skill"] == "stealth":
        state.player_hidden = result.total >= HIDE_DC
        output["hidden"] = state.player_hidden

    return output


def find_enemy(state: GameState, name: str) -> str:
    """Return the enemy's real name, ignoring case and spaces ("goblin" -> "Goblin")."""
    wanted = name.strip().lower()
    for real_name in state.enemies:
        if real_name.lower() == wanted:
            return real_name
    # The model only knows names, so list the real ones if it guesses wrong
    raise ValueError(f"Unknown target: {name}. Choose from {list(state.enemies)}")


def handle_attack(state: GameState, args: dict, rng) -> dict:
    # Small spelling differences in the name should not make an attack fail
    name = find_enemy(state, args["target"])
    target = state.enemies[name]

    # An enemy that ran away is no longer a valid target
    if name in state.fled:
        raise ValueError(f"{name} has fled and can't be attacked")

    # Attacking starts combat; attacking from hiding means the enemies are surprised
    begin_combat(state, rng, surprise=state.player_hidden)

    # Read the hidden state first, then clear it: attacking gives the player away
    advantage = state.player_hidden
    result = perform_attack(state.player, target, state.weapon, rng=rng,
                            advantage=advantage)
    state.player_hidden = False

    # A plain-English summary, with the real weapon, leaves nothing to invent
    attack = f"{state.player.name} attacks {name} with a {state.weapon.name.lower()}"
    if advantage:
        attack += " from hiding, with advantage"
    if result.attack.hit:
        extra = ", including Sneak Attack" if result.sneak_attack else ""
        summary = f"{attack} and HITS for {result.damage} damage{extra}."
    else:
        summary = f"{attack} and MISSES. No damage is dealt."

    # Send only what the model needs to tell the story, plus the dice for the player
    return {
        "summary": summary,
        "rolls": result.attack.rolls,
        "roll": result.attack.roll,
        "attack_total": result.attack.total,
        "advantage": advantage,
        "sneak_attack": result.sneak_attack,
        "hit": result.attack.hit,
        "critical": result.attack.critical,
        "damage": result.damage,
        "target_hp": result.target_hp,
        "target_down": result.target_down,
    }


def handle_use_item(state: GameState, args: dict, rng) -> dict:
    use_item(state.player, state.inventory, args["item"])
    return {"hp": state.player.hp, "max_hp": state.player.max_hp}


def handle_start_combat(state: GameState, args: dict, rng) -> dict:
    # The enemies noticed the player, so nobody is surprised and nobody is hidden
    state.player_hidden = False
    begin_combat(state, rng)
    return {"in_combat": True, "initiative": state.initiative}


# Maps each tool name to the Python function that runs it
HANDLERS = {
    "roll_check": handle_roll_check,
    "attack": handle_attack,
    "use_item": handle_use_item,
    "start_combat": handle_start_combat,
}


def execute_tool(state: GameState, name: str, args: dict, rng=random) -> str:
    """Run one tool call and return its result as a JSON string.

    Never raises: any problem is returned as {"error": ...} for the model to read.
    """
    # A tool the model made up
    if name not in HANDLERS:
        return json.dumps({"error": f"Unknown tool: {name}. Choose from {list(HANDLERS)}"})

    # Bad arguments become an error message the model can fix
    try:
        result = HANDLERS[name](state, args, rng)
    except (ValueError, KeyError) as error:
        return json.dumps({"error": str(error)})

    return json.dumps(result)
