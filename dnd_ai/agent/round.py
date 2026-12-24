import random
from dataclasses import dataclass

from dnd_ai.agent.awareness import enemy_notices
from dnd_ai.agent.enemy_ai import choose_enemy_action
from dnd_ai.agent.initiative import begin_combat, enemies_before_player
from dnd_ai.agent.language import player_language
from dnd_ai.agent.loop import ChatFn, run_turn
from dnd_ai.agent.rolls import RollEvent
from dnd_ai.agent.state import GameState
from dnd_ai.agent.tools import ACTION_TOOLS
from dnd_ai.rules.attack import perform_attack, resolve_attack
from dnd_ai.rules.weapon import SHORTSWORD


# The narrator only sees this prompt and the events, not the whole conversation
NARRATOR_PROMPT = (
    "You narrate what enemies do in a fantasy adventure. You are given the final "
    "outcome of each enemy attack. Describe exactly those outcomes in 1-2 vivid "
    "sentences, speaking to the player as 'you'. If an attack MISSES, the player "
    "is not touched at all. If it HITS, the player is hurt. "
    "Never mention numbers, dice, HP or game terms. Describe only the enemy's "
    "action and what happens to the player; never invent what the player does. "
    "Never describe lasting changes the outcome doesn't state: nobody drops a "
    "weapon, falls, flees or is knocked down."
)

# One angle per narration, taken in turn, so hits don't all read alike. Chosen
# by the code, not by quoting earlier narrations (the model copied those, hit
# or miss), and in a fixed rotation so the eval stays repeatable
NARRATION_ANGLES = (
    "the sound of the clash",
    "the place around you: stone, dust, shadows",
    "the enemy's face and snarl",
    "how your own body feels it",
    "the enemy's footwork",
    "the weapon's path through the air",
)

# Used when the whole conversation is sent instead (the old behaviour)
INLINE_INSTRUCTION = (
    "Narrate exactly these outcomes in 1-2 sentences. "
    "Do not change who hit or missed, and do not invent damage or weapons."
)


@dataclass
class RoundResult:
    """What happened in one round of play."""

    player_reply: str  # the DM narrating the player's action
    enemy_reply: str | None  # the DM narrating the enemies that acted after the player
    game_over: bool  # True once the player is at 0 HP
    enemy_first_reply: str | None = None  # enemies faster than the player, if any


def living_enemies(state: GameState) -> list[str]:
    """Return the names of enemies still in the fight."""
    # Moved onto GameState so the initiative code can use it too
    return state.active_enemies()


def run_enemy_turns(
    state: GameState,
    rng=random,
    chat: ChatFn | None = None,
    names: list[str] | None = None,
) -> list[str]:
    """The given enemies (default: every living one) each take one action.

    Whether enemies act is a rule, so the code decides that. What they do is
    chosen by the model when `chat` is given; without it, they always attack.
    Returns one log line per action.
    """
    log = []
    for name in (living_enemies(state) if names is None else names):
        # The model chooses when it is given; otherwise enemies just attack
        if chat is not None:
            action = choose_enemy_action(state, name, chat)
        else:
            action = "attack"
        # A fleeing enemy leaves the fight and skips its attack
        if action == "flee":
            state.fled.add(name)
            log.append(f"{name} FLEES from the fight and is gone.")
            continue

        # An attack from the database (a real stat block) if the enemy has one,
        # otherwise the old weapon-based attack
        profile = state.enemy_attacks.get(name)
        if profile is not None:
            result = resolve_attack(profile, state.player, rng=rng)
            weapon_name = profile.name.removesuffix(" attack").lower()  # "scimitar"
        else:
            weapon = state.enemy_weapons.get(name, SHORTSWORD)
            result = perform_attack(state.enemies[name], state.player, weapon, rng=rng)
            weapon_name = weapon.name.lower()

        # The DM's roll, behind the screen: the player learns hit or miss from
        # the story and their own HP; the numbers are kept for the DM view
        roll = result.attack
        outcome = ("CRITICAL HIT" if roll.critical else "HIT") if roll.hit else "MISS"
        state.rolls.append(RollEvent(
            name, "attack", "1d20", roll.rolls, roll.total - roll.roll, roll.total,
            visible=False, detail=f"vs AC {state.player.armor_class}: {outcome}",
            extra={"damage": result.damage},
        ))

        # Blunt wording and the real weapon name leave the model nothing to twist
        player = state.player
        if result.attack.hit:
            log.append(
                f"{name} attacks {player.name} with a {weapon_name} and HITS "
                f"for {result.damage} damage ({player.name} now at "
                f"{player.hp}/{player.max_hp} HP)."
            )
        else:
            log.append(
                f"{name} attacks {player.name} with a {weapon_name} and "
                f"MISSES ({player.name} takes no damage)."
            )

        # A downed player takes no more attacks
        if result.target_down:
            break
    return log


def run_enemy_phase(
    state: GameState,
    messages: list[dict],
    chat: ChatFn,
    names: list[str],
    rng=random,
    focused_narration: bool = True,
    enemy_chat: ChatFn | None = None,
    narrator_chat: ChatFn | None = None,
) -> str:
    """Run the given enemies' turns and return the DM's narration of them."""
    # The code runs the enemy turns; the result goes in as a world event
    lines = run_enemy_turns(state, rng, chat=enemy_chat, names=names)
    event = "Enemy turn. These outcomes are final: " + " ".join(lines)

    # If the last enemy fled, combat is over straight away, not next round
    if not living_enemies(state):
        state.in_combat = False

    return narrate_event(messages, narrator_chat or chat, event, focused_narration,
                         local_names(state), state.player.name)


def local_names(state: GameState) -> dict[str, str]:
    """Each enemy's Chinese name, from its aliases: {"Goblin": "哥布林"}."""
    names = {}
    for alias, real in state.enemy_aliases.items():
        if real not in names and any("\u4e00" <= ch <= "\u9fff" for ch in alias):
            names[real] = alias
    return names


def count_narrations(messages: list[dict]) -> int:
    """How many world events (enemy turns, being noticed) the DM has narrated."""
    return sum(1 for m in messages if m["role"] == "system"
               and (m["content"].startswith("Enemy turn") or "NOTICES" in m["content"]))


def narrate_event(messages: list[dict], chat: ChatFn, event: str,
                  focused_narration: bool = True, names: dict[str, str] | None = None,
                  player: str | None = None) -> str:
    """Have the DM narrate a world event, and keep both in the history."""
    # No tools during narration, so the model cannot act on the enemies' turn
    # The narrator never sees the player's words, so tell it their language
    language = player_language(messages)

    # The event names enemies in English; give the narrator the player's own
    # word for them, or it guesses (a goblin became a "矮人", a dwarf)
    name_hint = ""
    if language == "Chinese" and names:
        name_hint = " Call them: " + ", ".join(f"{real} = {local}" for real, local in names.items()) + "."
    # The event names the player too ("Rogue"); left alone, the narrator wrote
    # "罗格", "盗贼", even "游侠" (a ranger!). The player is always "you"
    if player:
        you = "你" if language == "Chinese" else "you"
        name_hint += f" {player} is the player: always call them {you}."
    if language == "Chinese":
        language = "Simplified Chinese"  # one narration came out in traditional characters

    if focused_narration:
        # The focused narrator sees no history, so without help it describes
        # every hit the same way: give each narration a different angle
        angle = NARRATION_ANGLES[count_narrations(messages) % len(NARRATION_ANGLES)]
        system = (f"{NARRATOR_PROMPT} Open your first sentence with {angle}, not "
                  f"with the enemy's name. Write in {language}.{name_hint}")
        # A short, single-purpose prompt: small models copy less and skip less
        narrator_messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": event},
        ]
        narration = chat(narrator_messages, [])
        messages.append({"role": "system", "content": event})
    else:
        messages.append({"role": "system",
                         "content": f"{event} {INLINE_INSTRUCTION} Write in {language}."})
        narration = chat(messages, [])

    # Keep both in the main history so the next turn remembers what happened
    messages.append(narration)
    return narration["content"]


def turn_did_nothing(state: GameState, turn_messages: list[dict]) -> bool:
    """Was the player's turn refused, or did every game action in it fail?

    Then nothing happened in the game, so the round doesn't move on. A turn
    with no tools at all (talking, dodging) still counts as a turn.
    """
    if state.action_refused:
        return True
    actions = [m for m in turn_messages
               if m["role"] == "tool" and m.get("tool_name") in ACTION_TOOLS]
    return bool(actions) and all('"error"' in m["content"] for m in actions)


def run_round(
    state: GameState,
    messages: list[dict],
    chat: ChatFn,
    rng=random,
    focused_narration: bool = True,
    retry_fake_calls: bool = True,
    enemy_chat: ChatFn | None = None,
    narrator_chat: ChatFn | None = None,
) -> RoundResult:
    """One round in initiative order.

    Enemies faster than the player act first, then the player, then the rest.
    In the round that combat starts, the player's action comes first.
    """
    first_reply = None

    # Enemies with a higher initiative act before the player's action, unless
    # they already did this round (the player's last try was refused)
    if state.in_combat:
        before = [name for name in enemies_before_player(state)
                  if name not in state.acted_this_round]
        if before:
            first_reply = run_enemy_phase(
                state, messages, chat, before, rng=rng,
                focused_narration=focused_narration, enemy_chat=enemy_chat,
                narrator_chat=narrator_chat,
            )
            state.acted_this_round += before

            # A player knocked out before their turn doesn't get to act
            if state.player.hp == 0:
                return RoundResult("", None, True, first_reply)

    # The player's words this round, for the awareness check afterwards
    action = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    turn_start = len(messages)
    reply = run_turn(state, messages, chat, rng=rng, retry_fake_calls=retry_fake_calls)

    # An impossible action: the DM has told the player, and the round waits
    # for their real action. Enemies that already went keep their place
    if turn_did_nothing(state, messages[turn_start:]):
        state.action_refused = False
        return RoundResult(reply, None, False, first_reply)

    # Killing the last enemy ends combat before anyone strikes back
    if not living_enemies(state):
        state.in_combat = False

    # Outside combat, any enemy that spots the player starts a fight. Nobody
    # attacks yet: initiative decides who goes first from the next round
    if not state.in_combat:
        if state.player_noticed:  # a failed stealth check: the rule decides
            spotted = living_enemies(state)
        elif enemy_chat is not None:  # anything else: the enemy's judgement
            spotted = [name for name in living_enemies(state)
                       if enemy_notices(state, name, action, reply, enemy_chat)]
        else:
            spotted = []
        state.player_noticed = False
        if spotted:
            begin_combat(state, rng)
            event = (f"{' and '.join(spotted)} NOTICES {state.player.name} and turns "
                     "hostile. Combat begins; nobody has attacked yet.")
            notice_reply = narrate_event(messages, narrator_chat or chat, event,
                                         focused_narration, local_names(state),
                                         state.player.name)
            state.acted_this_round = []
            return RoundResult(reply, notice_reply, False, first_reply)

    if not state.in_combat:
        state.acted_this_round = []
        return RoundResult(reply, None, False, first_reply)

    # The rest act now; enemies that already went this round don't act twice
    after = [name for name in living_enemies(state) if name not in state.acted_this_round]
    state.acted_this_round = []  # the round is over after this
    if not after:
        return RoundResult(reply, None, False, first_reply)

    enemy_reply = run_enemy_phase(
        state, messages, chat, after, rng=rng,
        focused_narration=focused_narration, enemy_chat=enemy_chat,
                narrator_chat=narrator_chat,
    )
    return RoundResult(reply, enemy_reply, state.player.hp == 0, first_reply)
