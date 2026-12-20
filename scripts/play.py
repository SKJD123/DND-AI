"""Play a short scene with the AI DM in the terminal.

Run from the project folder with:  python -m scripts.play
Type "quit" to stop.
"""
from dnd_ai.agent.llm import ollama_chat
from dnd_ai.agent.round import run_round
from dnd_ai.agent.state import GameState
from dnd_ai.rules.character import Character
from dnd_ai.rules.inventory import Inventory
from dnd_ai.rules.weapon import SHORTSWORD

SYSTEM_PROMPT = (
    "You are the Dungeon Master of a short fantasy adventure. "
    "The player is a rogue exploring a ruined watchtower; a goblin named Goblin "
    "guards the stairs. Keep replies to 2-3 sentences. "
    "Use the tools whenever an outcome is uncertain or an attack or item is used; "
    "call start_combat if the goblin notices the player and turns hostile; "
    "never invent dice results or HP. "
    "Describe results in the story; don't mention numbers unless the player asks."
)

state = GameState(
    player=Character("Rogue", {"dex": 16, "str": 9, "wis": 12},
                     skills={"stealth", "perception"},
                     armor_class=14, max_hp=12, hp=12),
    weapon=SHORTSWORD,
    inventory=Inventory({"Potion of Healing": 1}),
    enemies={"Goblin": Character("Goblin", {"dex": 14}, armor_class=13,
                                 max_hp=7, hp=7)},
    enemy_weapons={"Goblin": SHORTSWORD},
)
messages = [{"role": "system", "content": SYSTEM_PROMPT}]

print("You stand at the foot of a crumbling watchtower. (type 'quit' to stop)")
while True:
    action = input("\n> ").strip()
    if action.lower() == "quit":
        break
    messages.append({"role": "user", "content": action})
    result = run_round(state, messages, ollama_chat)
    print("\nDM:", result.player_reply)
    if result.enemy_reply:
        print("DM:", result.enemy_reply)

    goblin = state.enemies["Goblin"]
    combat = "in combat" if state.in_combat else "not in combat"
    print(f"   [Rogue {state.player.hp}/{state.player.max_hp} HP | "
          f"Goblin {goblin.hp}/{goblin.max_hp} HP | {combat}]")

    if result.game_over:
        print("\nYou fall. Game over.")
        break
