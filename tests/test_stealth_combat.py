import json

from tests.fakes import FakeLLM, SequenceDice, text, tool_call

from dnd_ai.agent.initiative import begin_combat, enemies_before_player
from dnd_ai.agent.round import run_round
from dnd_ai.agent.state import GameState
from dnd_ai.agent.tools import execute_tool
from dnd_ai.rules.character import Character
from dnd_ai.rules.inventory import Inventory
from dnd_ai.rules.weapon import SHORTSWORD


def make_state(goblin_hp=20):
    player = Character("Rogue", {"dex": 16}, skills={"stealth"}, armor_class=12,
                       max_hp=12, hp=12, sneak_attack_dice=1)
    goblin = Character("Goblin", {"dex": 14}, armor_class=13,
                       max_hp=goblin_hp, hp=goblin_hp)
    return GameState(player, SHORTSWORD, Inventory(), {"Goblin": goblin},
                     {"Goblin": SHORTSWORD})


def start(action):
    return [{"role": "system", "content": "You are the DM."},
            {"role": "user", "content": action}]


# A stealth total of 15 or more hides the player, whatever DC the model chose
def test_good_stealth_check_hides_player():
    state = make_state()
    result = json.loads(execute_tool(state, "roll_check",
                                     {"skill": "stealth", "dc": 10},
                                     rng=SequenceDice(10)))
    assert result["total"] == 15
    assert result["hidden"] is True
    assert state.player_hidden is True


# Initiative: player 10 + 3 = 13; surprised goblin rolls 18 and 4, keeps 4, + 2 = 6
def test_surprise_gives_enemies_disadvantage_on_initiative():
    state = make_state()
    begin_combat(state, rng=SequenceDice(10, 18, 4), surprise=True)
    assert state.in_combat is True
    assert state.initiative == {"Rogue": 13, "Goblin": 6}


# Initiative is rolled once: a second begin_combat uses no dice and changes nothing
def test_begin_combat_rolls_initiative_once():
    state = make_state()
    begin_combat(state, rng=SequenceDice(10, 18, 4))
    first = dict(state.initiative)
    begin_combat(state, rng=SequenceDice())
    assert state.initiative == first


# A stealth total below 15 does not hide the player, and the goblin spots them
def test_poor_stealth_check_does_not_hide_player():
    state = make_state()
    result = json.loads(execute_tool(state, "roll_check",
                                     {"skill": "stealth", "dc": 5},
                                     rng=SequenceDice(5)))
    assert result["total"] == 10
    assert result["hidden"] is False
    assert state.player_hidden is False
    assert result["noticed"] is True
    assert state.player_noticed is True


# Hiding successfully does not start combat
def test_good_stealth_check_does_not_start_combat():
    state = make_state()
    result = json.loads(execute_tool(state, "roll_check",
                                     {"skill": "stealth", "dc": 10},
                                     rng=SequenceDice(15)))
    assert "noticed" not in result
    assert state.player_noticed is False


# Failing to hide during combat just means not hidden: no new initiative
def test_failed_stealth_in_combat_keeps_initiative():
    state = make_state()
    state.in_combat = True
    state.initiative = {"Rogue": 14, "Goblin": 9}
    result = json.loads(execute_tool(state, "roll_check",
                                     {"skill": "stealth", "dc": 10},
                                     rng=SequenceDice(2)))  # one die only: no initiative rolls
    assert "noticed" not in result
    assert state.initiative == {"Rogue": 14, "Goblin": 9}


# Other checks never start combat
def test_failed_perception_does_not_start_combat():
    state = make_state()
    execute_tool(state, "roll_check", {"skill": "perception", "dc": 20}, rng=SequenceDice(2))
    assert state.in_combat is False


# Attacking from hiding: initiative 10, then 18 and 4 (surprised goblin keeps 4);
# attack 3 and 12 (advantage keeps 12); damage 4 + 3 and Sneak Attack 5 = 12
def test_attack_from_hiding_has_advantage_and_sneak_attack():
    state = make_state()
    state.player_hidden = True
    result = json.loads(execute_tool(state, "attack", {"target": "Goblin"},
                                     rng=SequenceDice(10, 18, 4, 3, 12, 4, 5)))
    assert result["damage"] == 12
    assert "with advantage" in result["summary"]
    assert "Sneak Attack" in result["summary"]
    assert state.player_hidden is False
    assert state.initiative == {"Rogue": 13, "Goblin": 6}


# A faster enemy goes before the player; on a tie the player goes first
def test_enemies_before_player():
    state = make_state()
    state.initiative = {"Rogue": 8, "Goblin": 15}
    assert enemies_before_player(state) == ["Goblin"]
    state.initiative = {"Rogue": 15, "Goblin": 15}
    assert enemies_before_player(state) == []


# A faster goblin acts before the player's turn, and not again after it
def test_faster_goblin_acts_before_player():
    state = make_state()
    state.in_combat = True
    state.initiative = {"Rogue": 8, "Goblin": 15}
    llm = FakeLLM(text("The goblin strikes first."), text("You wait."))
    result = run_round(state, start("I wait."), llm, rng=SequenceDice(10, 3))
    assert result.enemy_first_reply == "The goblin strikes first."
    assert result.player_reply == "You wait."
    assert result.enemy_reply is None
    assert state.player.hp == 7
