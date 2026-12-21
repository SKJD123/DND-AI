import json

from dnd_ai.agent.dice_log import describe_attack, describe_check, dice_lines


def tool_result(name, result):
    return {"role": "tool", "content": json.dumps(result), "tool_name": name}


def call(name, **arguments):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def test_check_line_shows_roll_modifier_dc_and_hidden():
    line = describe_check({"skill": "stealth", "dc": 15},
                          {"roll": 11, "modifier": 5, "total": 16, "success": True,
                           "hidden": True})
    assert line == "Stealth check: 11 +5 = 16 vs DC 15, success (hidden)"


# This is the miss from your play session: both advantage dice too low
def test_attack_line_shows_both_advantage_dice():
    line = describe_attack({"target": "goblin"},
                           {"rolls": [5, 3], "roll": 5, "attack_total": 10,
                            "advantage": True, "hit": False})
    assert line == "Attack on goblin: 5 and 3, keep 5 (advantage) +5 = 10, MISS"


def test_attack_line_shows_damage_and_sneak_attack():
    line = describe_attack({"target": "Goblin"},
                           {"rolls": [3, 12], "roll": 12, "attack_total": 17,
                            "advantage": True, "hit": True, "critical": False,
                            "damage": 12, "sneak_attack": True})
    assert line.endswith("HIT for 12 damage (Sneak Attack)")


# Calls and results are paired in order; errors and dice-free tools are skipped
def test_dice_lines_pairs_calls_with_results():
    messages = [
        call("attack", target="Dragon"),
        tool_result("attack", {"error": "Unknown target: Dragon"}),
        call("attack", target="Goblin"),
        tool_result("attack", {"rolls": [14], "roll": 14, "attack_total": 19,
                               "hit": True, "critical": False, "damage": 6}),
        call("start_combat"),
        tool_result("start_combat", {"in_combat": True}),
    ]
    assert dice_lines(messages) == ["Attack on Goblin: 14 +5 = 19, HIT for 6 damage"]
