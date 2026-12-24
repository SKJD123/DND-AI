import random

from dnd_ai.agent.rolls import RollEvent
from dnd_ai.agent.state import GameState
from dnd_ai.agent.table import TableEvent
from dnd_ai.rules.battle import roll_initiative

# A stealth check of at least this much hides the player (the Hide action's DC)
HIDE_DC = 15


def begin_combat(state: GameState, rng=random, surprise: bool = False,
                 player_acting: bool = True) -> None:
    """Start combat and roll initiative for everyone, once.

    If the player attacks from hiding, the enemies are surprised and roll
    initiative with disadvantage. `player_acting`: combat started in the middle
    of the player's own action (an attack, a spell), so round 1 starts now
    with the player's turn. False when an enemy noticed the player after
    their turn: round 1 then starts with the next round.
    """
    # Initiative is rolled once, when combat starts
    if state.in_combat:
        return
    state.events.append(TableEvent("combat_start"))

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
        state.events.append(RollEvent(
            name, "initiative", "1d20", [total - modifier], modifier, total,
            visible=name == state.player.name or state.open_enemy_initiative,
            detail=detail,
        ))

    # The order is table talk everyone hears; an enemy's number only if the table shows it
    state.events.append(TableEvent("initiative", {"order": [
        (name, state.initiative[name]
         if name == state.player.name or state.open_enemy_initiative else None)
        for name in order
    ]}))

    # The player's own action started the fight, so it is their turn right now
    # (whatever the order says: they struck first)
    if player_acting:
        start_round(state)
        announce_turn(state, state.player.name, first_strike=True)


def start_round(state: GameState) -> None:
    """Announce the next round of combat, once."""
    if state.round_started:
        return
    state.combat_round += 1
    state.round_started = True
    state.events.append(TableEvent("round_start", {"n": state.combat_round}))


def announce_turn(state: GameState, name: str, first_strike: bool = False) -> None:
    """Say whose turn it is, unless it was already said (a refused action keeps the turn)."""
    if state.current_turn == name:
        return
    state.current_turn = name
    data = {"who": name}
    if first_strike:
        data["first_strike"] = True
    state.events.append(TableEvent("turn_start", data))


def end_round(state: GameState) -> None:
    """Everyone has acted: the next round starts fresh."""
    state.acted_this_round = []
    state.round_started = False
    state.current_turn = None


def end_combat(state: GameState) -> None:
    """No enemy is left fighting: say so, and clear the combat bookkeeping."""
    if not state.in_combat:
        return
    state.in_combat = False
    state.combat_round = 0
    end_round(state)
    state.events.append(TableEvent("combat_end"))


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
