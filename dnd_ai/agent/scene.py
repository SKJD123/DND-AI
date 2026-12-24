import sqlite3

from dnd_ai.agent.state import GameState
from dnd_ai.content.loader import load_monster, load_weapon
from dnd_ai.rules.character import Character
from dnd_ai.rules.inventory import Inventory
from dnd_ai.rules.weapon import SHORTSWORD

SYSTEM_PROMPT_TEMPLATE = (
    "You are the Dungeon Master of a short fantasy adventure. "
    "The player is a rogue exploring a ruined watchtower; {enemy} "
    "guards the stairs. The rogue fights with a shortsword; they cannot cast "
    "spells and own only what is in their inventory. If the player asks for "
    "something their character cannot do, call not_possible instead of "
    "narrating an attempt, unless they explicitly insist on trying anyway. "
    "Keep replies to 2-3 sentences. "
    "Speak like a storyteller at the table: describe only what the character "
    "sees, hears and feels. Never mention game mechanics in the story - no "
    "turns, checks, hit points, combat starting, or being noticed - and never "
    "warn the player about what the game will do next; show it in the world "
    "instead (a creaking board, a guard's head turning). "
    "An attack result's target_condition (unhurt, wounded, bloodied, near death, "
    "down) tells you how hurt the enemy is: show it in your own words and vary "
    "them every time - a shallow cut, blood soaking its sleeve, it staggers and "
    "can barely stand. Plain words like 'moderately hurt' are fine too; never "
    "repeat the label itself or give numbers. "
    "Use the tools whenever an outcome is uncertain or an attack or item is used; "
    "any attempt to hurt an enemy, aimed anywhere (its legs, its arm), is an "
    "attack: call attack and never decide a hit or miss yourself; "
    "call start_combat if the goblin notices the player and turns hostile; "
    "never invent dice results or HP. "
    "Tool results are final: if a tool says MISSES, the attack misses completely. "
    "If a tool returns an error, the action did NOT happen: fix the call and try "
    "again, and never describe a failed action as if it worked. "
    "On the player's turn, describe only the player's action and its result; "
    "enemies act in their own turn, so never describe an enemy attacking then. "
    "Describe results in the story; don't mention numbers unless the player asks. "
    "When the player asks how a rule works, call lookup_rule and answer from its "
    "results only, citing the page like (SRD p.182). "
    "Always reply in the language of the player's latest message. "
    "If a check result says noticed, the goblin has spotted the player: "
    "describe it turning towards them."
)

# The original scene's prompt, kept for the narration eval
SYSTEM_PROMPT = SYSTEM_PROMPT_TEMPLATE.format(enemy="a goblin named Goblin")

# Other names the player may use for a goblin
GOBLIN_ALIASES = ("哥布林", "地精")


def system_prompt(state: GameState) -> str:
    """The DM prompt for this game, naming its enemy exactly as the tools expect it."""
    name = next(iter(state.enemies))
    return SYSTEM_PROMPT_TEMPLATE.format(enemy=f"an enemy called {name}")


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
        enemy_aliases={alias: "Goblin" for alias in GOBLIN_ALIASES},
    )


def new_game_from_content(conn: sqlite3.Connection, monster: str = "Goblin Warrior",
                          packs: list[str] | None = None,
                          player_hp: int = 12) -> GameState:
    """The watchtower scene with its enemy and weapon read from the content database."""
    packs = packs or ["srd-5.2"]
    enemy, attack = load_monster(conn, monster, packs)
    return GameState(
        player=Character("Rogue", {"dex": 16, "str": 9, "wis": 12},
                         skills={"stealth", "perception"},
                         armor_class=14, max_hp=player_hp, hp=player_hp,
                         sneak_attack_dice=1),
        weapon=load_weapon(conn, "Shortsword", packs),
        inventory=Inventory({"Potion of Healing": 1}),
        enemies={enemy.name: enemy},
        enemy_attacks={enemy.name: attack},
        enemy_aliases={alias: enemy.name for alias in GOBLIN_ALIASES},
    )
