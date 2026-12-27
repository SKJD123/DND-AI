"""Play a short scene with the AI DM in the terminal.

Run from the project folder with:  python -m scripts.play
Type "quit" to stop.
"""
from dnd_ai.agent.language import condition_label, player_language
from dnd_ai.rules.health import condition_of
from dnd_ai.agent.llm import make_ollama_chat, ollama_chat
from dnd_ai.agent.rolls import RollEvent
from dnd_ai.agent.round import local_names, run_round, start_player_turn
from dnd_ai.agent.table import Narration, TableEvent
from dnd_ai.agent.rules_qa import answer_rule_question, is_rule_question, strip_rule_prefix
from dnd_ai.agent.scene import SYSTEM_PROMPT, new_game, new_game_from_content, system_prompt
from dnd_ai.content.db import CONTENT_DB, connect
from dnd_ai.rag.rulebook import load_rulebook

# Show what the code actually did, so you can compare it with the story
DEBUG = True

# Checks each story of your attack against the dice; at temperature 0 the
# same story always gets the same verdict
judge_chat = make_ollama_chat(temperature=0)

# The enemy comes from the content database when it has been built
if CONTENT_DB.exists():
    hero = input("Play a rogue or a wizard? [rogue] ").strip().lower() or "rogue"
    state = new_game_from_content(connect(CONTENT_DB), hero="wizard" if hero.startswith("w") else "rogue")
    prompt = system_prompt(state)
else:
    print("(No content database: run python -m scripts.import_content for SRD monsters)")
    state = new_game()
    prompt = SYSTEM_PROMPT
try:
    state.rulebook = load_rulebook()  # lets the DM answer rule questions
except FileNotFoundError:
    print("(No SRD index found: run python -m scripts.build_index to enable rule lookups)")
messages = [{"role": "system", "content": prompt}]


def show_debug(new_messages: list[dict]) -> None:
    """Print the tool calls, tool results and enemy events from one round."""
    for message in new_messages:
        for call in message.get("tool_calls") or []:
            print(f"   (tool call) {call['function']['name']}({call['function']['arguments']})")
        if message["role"] == "tool":
            print(f"   (tool result) {message['content']}")
        elif message["role"] == "system":
            print(f"   (event) {message['content']}")
        # Rewritten before you saw it: the first draft, to compare
        for key, label in (("rewritten_from", "rewritten from"),
                           ("story_fixed_from", "story fixed, was")):
            if key in message:
                print(f"   ({label}) {message[key]}")


def show_events(events: list) -> None:
    """Print a round's events in the order they happened: table talk, dice and story.

    The player sees their own dice; the DM's stay behind the screen (shown
    only in debug mode). A web UI would send event.to_json() instead.
    """
    language = player_language(messages)
    names = local_names(state) if language == "Chinese" else {}
    for event in events:
        if isinstance(event, TableEvent) and event.kind == "refused":
            # Why an action didn't happen: the DM says it, in the code's words
            print("DM:", event.text(language, state.player.name, names))
        elif isinstance(event, TableEvent):
            print(f"\n== {event.text(language, state.player.name, names)}")
        elif isinstance(event, RollEvent):
            if event.visible:
                print(f"   [dice] {event.text()}")
            elif DEBUG:
                print(f"   [DM screen] {event.text()}")
        elif isinstance(event, Narration) and event.text:
            print("DM:", event.text)
    state.events.clear()


def show_status() -> None:
    """The player knows their own HP; an enemy only shows how hurt it looks."""
    enemy = next(iter(state.enemies.values()))
    combat = "in combat" if state.in_combat else "not in combat"
    looks = condition_label(condition_of(enemy), player_language(messages))
    slots = (" | slots " + ", ".join(f"L{lv} {n}" for lv, n in state.player.spell_slots.items())
             if state.player.spell_slots else "")
    print(f"   [{state.player.name} {state.player.hp}/{state.player.max_hp} HP{slots} | "
          f"{enemy.name}: {looks} | {combat}]")
    if DEBUG:
        print(f"   [DM screen] {enemy.name} {enemy.hp}/{enemy.max_hp} HP")


def game_over() -> None:
    print("\n" + TableEvent("game_over").text(player_language(messages)))


print("You stand at the foot of a crumbling watchtower. (type 'quit' to stop)")
print("Start a message with ? to ask a rules question without using your turn.")
while True:
    # In combat, enemies faster than the player act before the player is
    # asked, so the player decides after seeing what they did
    if state.in_combat:
        start = len(messages)
        before = start_player_turn(state, messages, ollama_chat, enemy_chat=ollama_chat)
        if DEBUG:
            show_debug(messages[start:])
        if before.events:
            show_events(before.events)
            show_status()
        if before.game_over:
            game_over()
            break

    action = input("\n> ").strip()
    if action.lower() == "quit":
        break
    # Out of character: answered on the side, no round passes, nobody acts
    if is_rule_question(action):
        reply, transcript = answer_rule_question(state, strip_rule_prefix(action), ollama_chat)
        if DEBUG:
            show_debug(transcript[2:])
        print("\nDM (rules):", reply)
        continue

    messages.append({"role": "user", "content": action})
    start = len(messages)
    result = run_round(state, messages, ollama_chat, enemy_chat=ollama_chat,
                       judge_chat=judge_chat)
    if DEBUG:
        show_debug(messages[start:])
    show_events(result.events)
    show_status()

    if result.game_over:
        game_over()
        break
