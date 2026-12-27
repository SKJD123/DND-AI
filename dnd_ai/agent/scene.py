import sqlite3

from dnd_ai.agent.language import CHINESE, MONSTER_LOCAL_NAMES, SPELL_LOCAL_NAMES
from dnd_ai.agent.state import GameState
from dnd_ai.content.loader import load_monster, load_spell, load_weapon
from dnd_ai.rules.character import Character
from dnd_ai.rules.inventory import Inventory
from dnd_ai.rules.weapon import SHORTSWORD

SYSTEM_PROMPT_TEMPLATE = (
    "You are the Dungeon Master of a short fantasy adventure. "
    "The player is a {hero} exploring a ruined watchtower; {enemy} "
    "guards the stairs. {abilities} They own only what is in their inventory. "
    "If the player asks for "
    "something their character cannot do, call not_possible instead of "
    "narrating an attempt, unless they explicitly insist on trying anyway. "
    "Keep replies to 2-3 sentences. "
    "Speak like a storyteller at the table: describe only what the character "
    "sees, hears and feels. Never mention game mechanics in the story - no "
    "turns, checks, hit points, combat starting, or being noticed - and never "
    "warn the player about what the game will do next; show it in the world "
    "instead (a creaking board, a guard's head turning). "
    "An attack result's target_condition (unhurt, wounded, bloodied, near death, "
    "down) tells you how hurt the enemy is: show it in your own words, fitting "
    "the damage type, and vary them every time. Plain words like 'moderately "
    "hurt' are fine too; never repeat the label itself or give numbers. "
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
    "Wounds fit the damage: fire burns, a blade cuts. Describe nothing lasting "
    "the result doesn't state: no enemy falls, kneels or drops its weapon. "
    "Describe results in the story; don't mention numbers unless the player asks. "
    "When the player asks how a rule works, call lookup_rule and answer from its "
    "results only, citing the page like (SRD p.182). "
    "Always reply in the language of the player's latest message. "
    "Speak to the player as 'you' (你); never write as the player ('I', 我). "
    "Never write the player's thoughts, feelings or next moves: describe only "
    "what they said they do and what happens. "
    "If a check result says noticed, the goblin has spotted the player: "
    "describe it turning towards them."
)

# The original scene's prompt, kept for the narration eval
ROGUE_ABILITIES = "The rogue fights with a shortsword and cannot cast spells."
SYSTEM_PROMPT = SYSTEM_PROMPT_TEMPLATE.format(
    hero="rogue", enemy="a goblin named Goblin", abilities=ROGUE_ABILITIES)

# Told to the narrator with world events: left to guess, it set the scene in
# a forest or a cave
PLACE = "inside a ruined stone watchtower, at the foot of its stairs"

# Other names the player may use for a goblin
GOBLIN_ALIASES = ("哥布林", "地精")


def system_prompt(state: GameState) -> str:
    """The DM prompt for this game, naming its enemy exactly as the tools expect it."""
    name = next(iter(state.enemies))
    player = state.player
    if player.known_spells:
        slots = ", ".join(f"level {level}: {left}" for level, left in player.spell_slots.items())
        # "Fire Bolt (火焰箭)": the DM sees exactly which Chinese name is which spell
        spells = ", ".join(f"{name} ({SPELL_LOCAL_NAMES[name]})" if name in SPELL_LOCAL_NAMES
                           else name for name in player.known_spells)
        abilities = (f"The {player.name.lower()} fights with a {state.weapon.name.lower()} and "
                     f"casts spells with cast_spell: {spells} "
                     f"(spell slots {slots}; cantrips need none). These are the only "
                     f"spells they know: if the player names any other spell, call "
                     f"not_possible and never cast a known spell in its place.")
    else:
        abilities = (f"The {player.name.lower()} fights with a "
                     f"{state.weapon.name.lower()} and cannot cast spells.")
    # Its Chinese name too, or a Chinese reply keeps the English one
    local = next((alias for alias, real in state.enemy_aliases.items()
                  if real == name and CHINESE.search(alias)), None)
    enemy = f"an enemy called {name}" + (f" ({local} in Chinese)" if local else "")
    return SYSTEM_PROMPT_TEMPLATE.format(hero=player.name.lower(),
                                         enemy=enemy, abilities=abilities)


def monster_aliases(name: str) -> dict[str, str]:
    """Other names for a monster, its own Chinese name first: "哥布林战士" -> "Goblin Warrior"."""
    aliases = {}
    if name in MONSTER_LOCAL_NAMES:
        aliases[MONSTER_LOCAL_NAMES[name]] = name
    for alias in GOBLIN_ALIASES:  # every enemy in this scene is a goblin of some kind
        aliases.setdefault(alias, name)
    return aliases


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
        place=PLACE,
    )


# A level 1 wizard: Int 16 (save DC 13, spell attack +5), two level 1 slots
WIZARD_SPELLS = ["Fire Bolt", "Burning Hands", "Magic Missile"]


def make_hero(hero: str, player_hp: int = 12) -> tuple[Character, str]:
    """The player's character and the weapon it carries."""
    if hero == "wizard":
        return Character("Wizard", {"str": 8, "dex": 14, "con": 14, "int": 16, "wis": 12, "cha": 10},
                         skills={"perception"}, armor_class=12, max_hp=8, hp=8,
                         spellcasting_ability="int", spell_slots={1: 2},
                         known_spells=list(WIZARD_SPELLS)), "Dagger"
    return Character("Rogue", {"dex": 16, "str": 9, "wis": 12},
                     skills={"stealth", "perception"}, armor_class=14,
                     max_hp=player_hp, hp=player_hp, sneak_attack_dice=1), "Shortsword"


def load_spellbook(conn: sqlite3.Connection, names: list[str], packs: list[str]) -> dict:
    """The known spells the game can cast; the rest stay known but uncastable."""
    book = {}
    for name in names:
        try:
            book[name] = load_spell(conn, name, packs)
        except ValueError:
            pass  # e.g. Magic Missile: cast_spell will say it isn't supported yet
    return book


def new_game_from_content(conn: sqlite3.Connection, monster: str = "Goblin Warrior",
                          packs: list[str] | None = None,
                          player_hp: int = 12, hero: str = "rogue") -> GameState:
    """The watchtower scene with its enemy, weapon and spells read from the content database."""
    packs = packs or ["srd-5.2"]
    enemy, attack = load_monster(conn, monster, packs)
    player, weapon = make_hero(hero, player_hp)
    return GameState(
        player=player,
        weapon=load_weapon(conn, weapon, packs),
        spellbook=load_spellbook(conn, player.known_spells, packs),
        inventory=Inventory({"Potion of Healing": 1}),
        enemies={enemy.name: enemy},
        enemy_attacks={enemy.name: attack},
        enemy_aliases=monster_aliases(enemy.name),
        place=PLACE,
    )
