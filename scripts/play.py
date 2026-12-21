"""Play a short scene with the AI DM in the terminal.

Run from the project folder with:  python -m scripts.play
Type "quit" to stop.
"""
from dnd_ai.agent.dice_log import dice_lines
from dnd_ai.agent.llm import ollama_chat
from dnd_ai.agent.round import run_round
from dnd_ai.agent.scene import SYSTEM_PROMPT, new_game

# Show what the code actually did, so you can compare it with the story
DEBUG = True

state = new_game()
messages = [{"role": "system", "content": SYSTEM_PROMPT}]


def show_debug(new_messages: list[dict]) -> None:
    """Print the tool calls, tool results and enemy events from one round."""
    for message in new_messages:
        for call in message.get("tool_calls") or []:
            print(f"   (tool call) {call['function']['name']}({call['function']['arguments']})")
        if message["role"] == "tool":
            print(f"   (tool result) {message['content']}")
        elif message["role"] == "system":
            print(f"   (event) {message['content']}")


print("You stand at the foot of a crumbling watchtower. (type 'quit' to stop)")
while True:
    action = input("\n> ").strip()
    if action.lower() == "quit":
        break
    messages.append({"role": "user", "content": action})
    start = len(messages)
    result = run_round(state, messages, ollama_chat, enemy_chat=ollama_chat)
    if DEBUG:
        show_debug(messages[start:])

    # Open dice: the player sees every roll they made this round
    for line in dice_lines(messages[start:]):
        print(f"   [dice] {line}")
    if result.enemy_first_reply:
        print("\nDM:", result.enemy_first_reply)
    if result.player_reply:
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
