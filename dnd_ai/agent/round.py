import random
from dataclasses import dataclass

from dnd_ai.agent.loop import ChatFn, run_turn
from dnd_ai.agent.state import GameState
from dnd_ai.rules.attack import perform_attack
from dnd_ai.rules.weapon import SHORTSWORD


@dataclass
class RoundResult:
    """What happened in one round of play."""

    player_reply: str  # the DM narrating the player's action
    enemy_reply: str | None  # the DM narrating the enemies, if they acted
    game_over: bool  # True once the player is at 0 HP


def living_enemies(state: GameState) -> list[str]:
    """Return the names of enemies with more than 0 HP."""
    return [name for name, enemy in state.enemies.items() if enemy.hp > 0]


def run_enemy_turns(state: GameState, rng=random) -> list[str]:
    """Every living enemy attacks the player. Returns one log line per attack.

    No LLM is involved: whether enemies act is a rule, so the code decides.
    """
    log = []
    for name in living_enemies(state):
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
    state: GameState, messages: list[dict], chat: ChatFn, rng=random
) -> RoundResult:
    """One round: the player's turn, then the enemies' turns if in combat."""
    reply = run_turn(state, messages, chat, rng=rng)

    # Killing the last enemy ends combat before anyone strikes back
    if not living_enemies(state):
        state.in_combat = False
    if not state.in_combat:
        return RoundResult(reply, None, False)

    # The code runs the enemy turns; the result goes in as a world event
    lines = run_enemy_turns(state, rng)
    messages.append({
        "role": "system",
        "content": (
            "Enemy turn. These outcomes are final: " + " ".join(lines)
            + " Narrate exactly these outcomes in 1-2 sentences. "
            "Do not change who hit or missed, and do not invent damage or weapons."
        ),
    })

    # No tools during narration, so the model cannot act on the enemies' turn
    narration = chat(messages, [])
    messages.append(narration)

    return RoundResult(reply, narration["content"], state.player.hp == 0)
