import random

from dnd_ai.agent.rolls import RollEvent
from dnd_ai.agent.state import GameState
from dnd_ai.rules.battle import roll_initiative

# A stealth check of at least this much hides the player (the Hide action's DC)
HIDE_DC = 15


def begin_combat(state: GameState, rng=random, surprise: bool = False) -> None:
    """Start combat and roll initiative for everyone, once.

    If the player attacks from hiding, the enemies are surprised and roll
    initiative with disadvantage.
    """
    # Initiative is rolled once, when combat starts
    if state.in_combat:
        return

    # The player rolls first, then each enemy; surprised enemies roll with disadvantage
    state.in_combat = True
    state.initiative[state.player.name] = roll_initiative(state.player, rng=rng)
    for name in state.active_enemies():
        state.initiative[name] = roll_initiative(state.enemies[name], rng=rng, disadvantage=surprise)

    # The DM rolls for monsters; whether players see those numbers is up to
    # the table (open_enemy_initiative). Highest first: the turn order
    order = sorted(state.initiative, key=state.initiative.get, reverse=True)
    for place, name in enumerate(order, start=1):
        creature = state.player if name == state.player.name else state.enemies[name]
        modifier = creature.ability_modifier("dex")
        total = state.initiative[name]
        detail = f"(turn {place})"
        if surprise and name != state.player.name:
            detail += " surprised"
        state.rolls.append(RollEvent(
            name, "initiative", "1d20", [total - modifier], modifier, total,
            visible=name == state.player.name or state.open_enemy_initiative,
            detail=detail,
        ))


def enemies_before_player(state: GameState) -> list[str]:
    """Active enemies whose initiative beats the player's; the player wins ties."""
    player_score = state.initiative.get(state.player.name)

    # No initiative yet means combat hasn't started: nobody goes first
    if player_score is None:
        return []

    # An enemy with no score (e.g. joined later) counts as 0, so it goes after
    return [
        name for name in state.active_enemies()
        if state.initiative.get(name, 0) > player_score
    ]
