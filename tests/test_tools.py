import json

from dnd_ai.agent.state import GameState
from dnd_ai.agent.tools import TOOLS, execute_tool
from dnd_ai.rules.character import Character
from dnd_ai.rules.inventory import Inventory
from dnd_ai.rules.weapon import SHORTSWORD


class SequenceDice:
    """Fake dice that roll the given values in order."""

    def __init__(self, *values):
        self.values = list(values)

    def randint(self, a, b):
        return self.values.pop(0)


def make_state():
    player = Character("Rogue", {"dex": 16, "str": 9}, skills={"stealth"},
                       max_hp=12, hp=5)
    goblin = Character("Goblin", {"dex": 14}, armor_class=13, max_hp=10, hp=10)
    return GameState(player, SHORTSWORD, Inventory({"Potion of Healing": 1}),
                     {"Goblin": goblin})


# Every tool in the menu has a handler (catches typos in either place)
def test_every_tool_has_a_handler():
    state = make_state()
    for tool in TOOLS:
        name = tool["function"]["name"]
        assert "Unknown tool" not in execute_tool(state, name, {})


# The result comes back as JSON text the model can read
def test_roll_check_returns_json():
    result = json.loads(
        execute_tool(make_state(), "roll_check", {"skill": "stealth", "dc": 15},
                     rng=SequenceDice(10))
    )
    assert result["total"] == 15
    assert result["success"] is True


# Attack rolls 10 + 5 to hit AC 13, then 1d6 + 3 with a 4 deals 7 damage
def test_attack_damages_enemy():
    state = make_state()
    result = json.loads(
        execute_tool(state, "attack", {"target": "Goblin"}, rng=SequenceDice(15, 5, 10, 4))
    )
    assert result["hit"] is True
    assert result["damage"] == 7
    assert result["target_condition"] == "bloodied"  # 3 of 10 HP; no number for the DM to read out
    assert "target_hp" not in result
    assert state.enemies["Goblin"].hp == 3


# An unknown target comes back as an error that lists the real enemies
def test_attack_unknown_target_returns_error():
    result = json.loads(execute_tool(make_state(), "attack", {"target": "Dragon"}))
    assert "error" in result
    assert "Goblin" in result["error"]


# The potion heals 5 + 7 = 12 (the max) and is used up
def test_use_item_heals_and_empties_inventory():
    state = make_state()
    result = json.loads(
        execute_tool(state, "use_item", {"item": "Potion of Healing"})
    )
    assert result["hp"] == 12
    assert state.inventory.count("Potion of Healing") == 0


# A tool the model made up is reported, not raised
def test_unknown_tool_returns_error():
    result = json.loads(execute_tool(make_state(), "fly", {}))
    assert "error" in result


# A missing argument (KeyError inside the handler) is reported, not raised
def test_missing_argument_returns_error():
    result = json.loads(execute_tool(make_state(), "roll_check", {"skill": "stealth"}))
    assert "error" in result


# The model wrote "goblin" in your play session; case and spaces are forgiven
def test_attack_target_ignores_case():
    state = make_state()
    result = json.loads(
        execute_tool(state, "attack", {"target": " goblin "}, rng=SequenceDice(15, 5, 10, 4))
    )
    assert "error" not in result
    assert state.enemies["Goblin"].hp == 3


# The summary names the real weapon, so the model has no reason to invent one
def test_attack_summary_names_weapon():
    result = json.loads(
        execute_tool(make_state(), "attack", {"target": "Goblin"}, rng=SequenceDice(15, 5, 10, 4))
    )
    assert "shortsword" in result["summary"]
    assert "HITS for 7 damage" in result["summary"]



# The player's own language works as a target name
def test_attack_accepts_chinese_alias():
    state = make_state()
    state.enemy_aliases = {"哥布林": "Goblin"}
    result = json.loads(execute_tool(state, "attack", {"target": "哥布林"},
                                     rng=SequenceDice(15, 5, 2, 2)))
    assert "error" not in result
    assert "Goblin" in result["summary"]


# Errors keep Chinese readable, and tell the model to retry with the real name
def test_unknown_target_error_is_readable():
    raw = execute_tool(make_state(), "attack", {"target": "兽人"})
    assert "兽人" in raw
    assert "call the tool again" in json.loads(raw)["error"]
