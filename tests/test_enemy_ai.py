import json

from tests.fakes import FakeLLM, SequenceDice, text, tool_call

from dnd_ai.agent.enemy_ai import ENEMY_TOOLS, choose_enemy_action
from dnd_ai.agent.round import living_enemies, run_enemy_turns, run_round
from dnd_ai.agent.state import GameState
from dnd_ai.agent.tools import execute_tool
from dnd_ai.rules.character import Character
from dnd_ai.rules.inventory import Inventory
from dnd_ai.rules.weapon import SHORTSWORD


def make_state(goblin_hp=10):
    player = Character("Rogue", {"dex": 16}, armor_class=12, max_hp=12, hp=12)
    goblin = Character("Goblin", {"dex": 14}, armor_class=13, max_hp=10, hp=goblin_hp)
    return GameState(player, SHORTSWORD, Inventory(), {"Goblin": goblin},
                     {"Goblin": SHORTSWORD}, in_combat=True)


# The model's choice is used when it is allowed, and only enemy tools are offered
def test_badly_hurt_goblin_can_flee():
    llm = FakeLLM(tool_call("flee"))
    assert choose_enemy_action(make_state(goblin_hp=3), "Goblin", llm) == "flee"
    assert llm.tools_seen[0] == ENEMY_TOOLS


# Fleeing is a rule: at full HP the choice is overruled and the goblin attacks
def test_healthy_goblin_cannot_flee():
    llm = FakeLLM(tool_call("flee"))
    assert choose_enemy_action(make_state(goblin_hp=10), "Goblin", llm) == "attack"


# A reply with only text is not a choice, so the goblin attacks
def test_text_reply_falls_back_to_attack():
    llm = FakeLLM(text("It growls."))
    assert choose_enemy_action(make_state(), "Goblin", llm) == "attack"


# A tool that is not on the enemy menu is ignored, so the goblin attacks
def test_unknown_action_falls_back_to_attack():
    llm = FakeLLM(tool_call("cast_fireball"))
    assert choose_enemy_action(make_state(), "Goblin", llm) == "attack"


# A goblin that flees leaves the fight and does not attack this round
def test_fleeing_goblin_leaves_the_fight():
    state = make_state(goblin_hp=3)
    log = run_enemy_turns(state, rng=SequenceDice(), chat=FakeLLM(tool_call("flee")))
    assert "Goblin" in state.fled
    assert "Goblin" not in living_enemies(state)
    assert "FLEES" in log[0]
    assert state.player.hp == 12


# A goblin that fled can't be attacked any more
def test_cannot_attack_fled_goblin():
    state = make_state(goblin_hp=3)
    state.fled.add("Goblin")
    result = json.loads(execute_tool(state, "attack", {"target": "Goblin"}))
    assert "error" in result


# run_round passes enemy_chat through, so the model's choice reaches the game
def test_run_round_uses_enemy_chat():
    state = make_state(goblin_hp=3)
    llm = FakeLLM(text("You hesitate."), text("The goblin runs for the stairs."))
    result = run_round(state, [{"role": "user", "content": "I wait."}], llm,
                       enemy_chat=FakeLLM(tool_call("flee")))
    assert "Goblin" in state.fled
    assert result.enemy_reply == "The goblin runs for the stairs."


# When the last enemy flees, combat ends in the same round
def test_combat_ends_as_soon_as_last_enemy_flees():
    state = make_state(goblin_hp=3)
    llm = FakeLLM(text("You hesitate."), text("The goblin runs."))
    run_round(state, [{"role": "user", "content": "I wait."}], llm,
              enemy_chat=FakeLLM(tool_call("flee")))
    assert state.in_combat is False

