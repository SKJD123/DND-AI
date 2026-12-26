import pytest

from tests.fakes import FakeLLM, SequenceDice, text, tool_call

from dnd_ai.agent.awareness import AWARENESS_TOOLS, enemy_notices
from dnd_ai.agent.round import run_round
from tests.test_round import make_state, start


# The model's choice is read from its tool call
@pytest.mark.parametrize("reply, noticed", [
    (tool_call("notice"), True),
    (tool_call("unaware"), False),
    (text("The goblin notices you!"), False),  # text is not a choice
    (tool_call("attack"), False),  # not on the menu
])
def test_enemy_notices_reads_the_choice(reply, noticed):
    llm = FakeLLM(reply)
    assert enemy_notices(make_state(), "Goblin", "I walk in.", "You walk in.", llm) is noticed
    assert llm.tools_seen == [AWARENESS_TOOLS]


# A hidden player can't be noticed, and the model isn't even asked
def test_hidden_player_is_not_noticed():
    state = make_state()
    state.player_hidden = True
    assert enemy_notices(state, "Goblin", "I wait.", "You wait.", FakeLLM()) is False


# The model sees the player's action and what happened
def test_enemy_notices_sees_action_and_outcome():
    llm = FakeLLM(tool_call("unaware"))
    enemy_notices(make_state(), "Goblin", "我大摇大摆地走上楼梯", "你走上了楼梯。", llm)
    question = llm.calls[0][1]["content"]
    assert "我大摇大摆地走上楼梯" in question and "你走上了楼梯。" in question


# Walking up in plain sight: the goblin notices, combat starts, nobody attacks yet
def test_being_noticed_starts_combat_without_attacks():
    state = make_state()
    dm = FakeLLM(text("You stride up the stairs."), text("The goblin spins round, blade drawn."))
    goblin = FakeLLM(tool_call("notice"))

    result = run_round(state, start("I walk straight up the stairs."), dm,
                       rng=SequenceDice(12, 8), enemy_chat=goblin)

    assert state.in_combat is True
    assert set(state.initiative) == {"Rogue", "Goblin"}
    assert state.player.hp == state.player.max_hp  # no attack this round
    assert result.enemy_reply == "The goblin spins round, blade drawn."
    assert "NOTICES" in dm.calls[-1][1]["content"]


# Unnoticed: no combat, no narration
def test_unnoticed_player_stays_out_of_combat():
    state = make_state()
    result = run_round(state, start("I look at the tower from the trees."),
                       FakeLLM(text("The tower looms.")), enemy_chat=FakeLLM(tool_call("unaware")))
    assert state.in_combat is False
    assert result.enemy_reply is None


# Without an enemy model (most tests), nothing is asked
def test_no_awareness_check_without_enemy_chat():
    state = make_state()
    run_round(state, start("I shout at the goblin."), FakeLLM(text("You shout.")))
    assert state.in_combat is False


# A failed stealth check starts combat by rule, even without an enemy model,
# and the goblin doesn't get a free attack (stealth 3, then initiative 12 and 8)
def test_failed_stealth_starts_combat_without_attacks():
    state = make_state()
    dm = FakeLLM(tool_call("roll_check", skill="stealth", dc=12),
                 text("A pebble skitters under your boot."),
                 text("The goblin's head snaps round."))

    result = run_round(state, start("I sneak towards the goblin."), dm,
                       rng=SequenceDice(3, 12, 8))

    assert state.in_combat is True
    assert state.player_noticed is False  # used up
    assert state.player.hp == state.player.max_hp
    assert result.enemy_reply == "The goblin's head snaps round."
