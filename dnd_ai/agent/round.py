import random
from dataclasses import dataclass

from dnd_ai.agent.enemy_ai import choose_enemy_action
from dnd_ai.agent.initiative import enemies_before_player
from dnd_ai.agent.loop import ChatFn, run_turn
from dnd_ai.agent.state import GameState
from dnd_ai.rules.attack import perform_attack
from dnd_ai.rules.weapon import SHORTSWORD


# The narrator only sees this prompt and the events, not the whole conversation
NARRATOR_PROMPT = (
    "You narrate what enemies do in a fantasy adventure. You are given the final "
    "outcome of each enemy attack. Describe exactly those outcomes in 1-2 vivid "
    "sentences, speaking to the player as 'you'. If an attack MISSES, the player "
    "is not touched at all. If it HITS, the player is hurt. "
    "Never mention numbers, dice, HP or game terms."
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

        weapon = state.enemy_weapons.get(name, SHORTSWORD)
        result = perform_attack(state.enemies[name], state.player, weapon, rng=rng)

        # Blunt wording and the real weapon name leave the model nothing to twist
        player = state.player
        if result.attack.hit:
            log.append(
                f"{name} attacks {player.name} with a {weapon.name.lower()} and HITS "
                f"for {result.damage} damage ({player.name} now at "
                f"{player.hp}/{player.max_hp} HP)."
            )
        else:
            log.append(
                f"{name} attacks {player.name} with a {weapon.name.lower()} and "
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
) -> str:
    """Run the given enemies' turns and return the DM's narration of them."""
    # The code runs the enemy turns; the result goes in as a world event
    lines = run_enemy_turns(state, rng, chat=enemy_chat, names=names)
    event = "Enemy turn. These outcomes are final: " + " ".join(lines)

    # If the last enemy fled, combat is over straight away, not next round
    if not living_enemies(state):
        state.in_combat = False

    # No tools during narration, so the model cannot act on the enemies' turn
    if focused_narration:
        # A short, single-purpose prompt: small models copy less and skip less
        narrator_messages = [
            {"role": "system", "content": NARRATOR_PROMPT},
            {"role": "user", "content": event},
        ]
        narration = chat(narrator_messages, [])
        messages.append({"role": "system", "content": event})
    else:
        messages.append({"role": "system", "content": event + " " + INLINE_INSTRUCTION})
        narration = chat(messages, [])

    # Keep both in the main history so the next turn remembers what happened
    messages.append(narration)
    return narration["content"]


def run_round(
    state: GameState,
    messages: list[dict],
    chat: ChatFn,
    rng=random,
    focused_narration: bool = True,
    retry_fake_calls: bool = True,
    enemy_chat: ChatFn | None = None,
) -> RoundResult:
    """One round in initiative order.

    Enemies faster than the player act first, then the player, then the rest.
    In the round that combat starts, the player's action comes first.
    """
    first_reply = None
    acted: list[str] = []  # enemies that already acted this round

    # Enemies with a higher initiative act before the player's action
    if state.in_combat:
        before = enemies_before_player(state)
        if before:
            first_reply = run_enemy_phase(
                state, messages, chat, before, rng=rng,
                focused_narration=focused_narration, enemy_chat=enemy_chat,
            )
            acted = before

            # A player knocked out before their turn doesn't get to act
            if state.player.hp == 0:
                return RoundResult("", None, True, first_reply)

    reply = run_turn(state, messages, chat, rng=rng, retry_fake_calls=retry_fake_calls)

    # Killing the last enemy ends combat before anyone strikes back
    if not living_enemies(state):
        state.in_combat = False
    if not state.in_combat:
        return RoundResult(reply, None, False, first_reply)

    # The rest act now; enemies that already went this round don't act twice
    after = [name for name in living_enemies(state) if name not in acted]
    if not after:
        return RoundResult(reply, None, False, first_reply)

    enemy_reply = run_enemy_phase(
        state, messages, chat, after, rng=rng,
        focused_narration=focused_narration, enemy_chat=enemy_chat,
    )
    return RoundResult(reply, enemy_reply, state.player.hp == 0, first_reply)
