from tests.fakes import FakeLLM, SequenceDice, text, tool_call

from dnd_ai.agent.round import NARRATOR_PROMPT, run_round
from dnd_ai.agent.state import GameState
from dnd_ai.rules.character import Character
from dnd_ai.rules.inventory import Inventory
from dnd_ai.rules.weapon import SHORTSWORD


def make_state(player_hp=12, goblin_hp=10, in_combat=False):
    player = Character("Rogue", {"dex": 16}, armor_class=12, max_hp=12, hp=player_hp)
    goblin = Character("Goblin", {"dex": 14}, armor_class=13,
                       max_hp=goblin_hp, hp=goblin_hp)
    return GameState(player, SHORTSWORD, Inventory(), {"Goblin": goblin},
                     {"Goblin": SHORTSWORD}, in_combat=in_combat)


def start(action):
    return [{"role": "system", "content": "You are the DM."},
            {"role": "user", "content": action}]


# Outside combat, the goblin does nothing and the DM is asked only once
def test_no_enemy_turn_outside_combat():
    state = make_state()
    llm = FakeLLM(text("You look around the tower."))
    result = run_round(state, start("I look around."), llm)
    assert result.enemy_reply is None
    assert len(llm.calls) == 1
    assert state.player.hp == 12


def attack_then_goblin_strikes_back():
    """Initiative 15 and 5, your hit for 7 (dice 10, 4), then the goblin hits you for 5 (10, 3)."""
    state = make_state()
    llm = FakeLLM(tool_call("attack", target="Goblin"), text("You hit."),
                  text("It slashes back."))
    result = run_round(state, start("I attack the goblin."), llm,
                       rng=SequenceDice(15, 5, 10, 4, 10, 3))
    return state, llm, result


# Attacking starts combat, so the goblin strikes back in the same round
def test_attack_starts_combat_and_goblin_strikes_back():
    state, llm, result = attack_then_goblin_strikes_back()
    assert state.in_combat is True
    assert state.enemies["Goblin"].hp == 3
    assert state.player.hp == 7
    assert result.player_reply == "You hit."
    assert result.enemy_reply == "It slashes back."
    assert result.game_over is False


# The enemy narration is offered no tools, so the model can't act during it
def test_enemy_narration_gets_no_tools():
    state, llm, result = attack_then_goblin_strikes_back()
    assert llm.tools_seen[-1] == []


# Focused narration sends only the narrator prompt and the event, not the history
def test_focused_narration_sees_only_the_event():
    state, llm, result = attack_then_goblin_strikes_back()
    narrator_messages = llm.calls[-1]
    assert len(narrator_messages) == 2
    assert narrator_messages[0]["content"].startswith(NARRATOR_PROMPT)
    assert narrator_messages[1]["content"].startswith("Enemy turn")


# The old behaviour, kept for comparison in the evals, sends the whole history
def test_unfocused_narration_sees_whole_history():
    state = make_state()
    llm = FakeLLM(tool_call("attack", target="Goblin"), text("You hit."),
                  text("It slashes back."))
    run_round(state, start("I attack the goblin."), llm,
              rng=SequenceDice(15, 5, 10, 4, 10, 3), focused_narration=False)
    assert llm.calls[-1][1]["content"] == "I attack the goblin."
    assert llm.calls[-1][-1]["role"] == "system"


# Killing the last enemy ends combat before it can strike back
def test_killing_last_enemy_ends_combat():
    state = make_state(goblin_hp=5)
    llm = FakeLLM(tool_call("attack", target="Goblin"), text("The goblin falls."))
    result = run_round(state, start("I attack the goblin."), llm,
                       rng=SequenceDice(15, 5, 10, 4))
    assert state.in_combat is False
    assert result.enemy_reply is None
    assert len(llm.calls) == 2
    assert state.player.hp == 12


# A goblin hit that drops the player to 0 HP ends the game
def test_player_at_zero_hp_ends_game():
    state = make_state(player_hp=3, in_combat=True)
    llm = FakeLLM(text("You hesitate."), text("The goblin strikes."))
    result = run_round(state, start("I wait."), llm, rng=SequenceDice(10, 3))
    assert state.player.hp == 0
    assert result.game_over is True


# The enemy event states the outcome bluntly, with the real weapon name
def test_enemy_event_states_outcome_bluntly():
    state, llm, result = attack_then_goblin_strikes_back()
    event = llm.calls[-1][-1]["content"]
    assert "HITS for 5 damage" in event
    assert "shortsword" in event
    assert "final" in event
