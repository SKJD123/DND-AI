import random
from dataclasses import dataclass

from dnd_ai.agent.enemy_ai import choose_enemy_action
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
    enemy_reply: str | None  # the DM narrating the enemies, if they acted
    game_over: bool  # True once the player is at 0 HP


def living_enemies(state: GameState) -> list[str]:
    """Return the names of enemies still in the fight."""
    # Fled enemies still have HP but are out of the fight
    return [
        name for name, enemy in state.enemies.items()
        if enemy.hp > 0 and name not in state.fled
    ]


def run_enemy_turns(state: GameState, rng=random, chat: ChatFn | None = None) -> list[str]:
    """Every living enemy takes one action. Returns one log line per action.

    Whether enemies act is a rule, so the code decides that. What they do is
    chosen by the model when `chat` is given; without it, they always attack.
    """
    log = []
    for name in living_enemies(state):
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


def run_round(
    state: GameState,
    messages: list[dict],
    chat: ChatFn,
    rng=random,
    focused_narration: bool = True,
    retry_fake_calls: bool = True,
    enemy_chat: ChatFn | None = None,
) -> RoundResult:
    """One round: the player's turn, then the enemies' turns if in combat.

    focused_narration sends the narrator only the events, not the whole history.
    """
    reply = run_turn(state, messages, chat, rng=rng, retry_fake_calls=retry_fake_calls)

    # Killing the last enemy ends combat before anyone strikes back
    if not living_enemies(state):
        state.in_combat = False
    if not state.in_combat:
        return RoundResult(reply, None, False)

    # The code runs the enemy turns; the result goes in as a world event
    # enemy_chat lets the model choose each enemy's action
    lines = run_enemy_turns(state, rng, chat=enemy_chat)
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

    return RoundResult(reply, narration["content"], state.player.hp == 0)
