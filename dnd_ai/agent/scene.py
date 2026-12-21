from dnd_ai.agent.state import GameState
from dnd_ai.rules.character import Character
from dnd_ai.rules.inventory import Inventory
from dnd_ai.rules.weapon import SHORTSWORD

SYSTEM_PROMPT = (
    "You are the Dungeon Master of a short fantasy adventure. "
    "The player is a rogue exploring a ruined watchtower; a goblin named Goblin "
    "guards the stairs. The rogue fights with a shortsword. "
    "Keep replies to 2-3 sentences. "
    "Use the tools whenever an outcome is uncertain or an attack or item is used; "
    "call start_combat if the goblin notices the player and turns hostile; "
    "never invent dice results or HP. "
    "Tool results are final: if a tool says MISSES, the attack misses completely. "
    "If a tool returns an error, the action did NOT happen: fix the call and try "
    "again, and never describe a failed action as if it worked. "
    "On the player's turn, describe only the player's action and its result; "
    "enemies act in their own turn, so never describe an enemy attacking then. "
    "Describe results in the story; don't mention numbers unless the player asks."
)


def new_game(player_hp: int = 12, goblin_hp: int = 7) -> GameState:
    """The watchtower scene: a rogue, one goblin and one healing potion."""
    return GameState(
        player=Character("Rogue", {"dex": 16, "str": 9, "wis": 12},
                         skills={"stealth", "perception"},
                         armor_class=14, max_hp=player_hp, hp=player_hp,
                         sneak_attack_dice=1),
        weapon=SHORTSWORD,
        inventory=Inventory({"Potion of Healing": 1}),
        enemies={"Goblin": Character("Goblin", {"dex": 14}, armor_class=13,
                                     max_hp=goblin_hp, hp=goblin_hp)},
        enemy_weapons={"Goblin": SHORTSWORD},
    )
