import json

import pytest

from dnd_ai.agent.language import player_language
from dnd_ai.agent.loop import run_turn
from dnd_ai.agent.round import run_round
from dnd_ai.agent.rules_qa import (
    RULE_TOOLS,
    answer_rule_question,
    is_rule_question,
    strip_rule_prefix,
)
from dnd_ai.agent.scene import new_game
from tests.fakes import FakeLLM, SequenceDice, text, tool_call
from tests.test_lookup_rule import GRAPPLED, fake_rulebook
from tests.test_round import make_state


@pytest.mark.parametrize("message, expected", [
    ("?how does grappling work", True),
    ("？被擒抱了还能移动吗", True),
    ("  ? 偷袭需要什么条件", True),
    ("/rule cover", True),
    ("I attack the goblin", False),
    ("我可以偷袭他吗？", False),  # a ? at the END is the character asking in the story
])
def test_is_rule_question(message, expected):
    assert is_rule_question(message) is expected


@pytest.mark.parametrize("message, question", [
    ("？被擒抱了还能移动吗", "被擒抱了还能移动吗"),
    ("? how does cover work", "how does cover work"),
    ("/rule cover", "cover"),
])
def test_strip_rule_prefix(message, question):
    assert strip_rule_prefix(message) == question


@pytest.mark.parametrize("content, language", [
    ("I attack the goblin", "English"),
    ("我攻击哥布林", "Chinese"),
    ("我用 shortsword 攻击 Goblin", "Chinese"),  # mixed counts as Chinese
])
def test_player_language(content, language):
    assert player_language([{"role": "user", "content": content}]) == language


def in_combat_game():
    state = new_game()
    state.rulebook = fake_rulebook(GRAPPLED)
    state.in_combat = True
    state.initiative = {"Rogue": 5, "Goblin": 20}  # the goblin is faster
    return state


# A rules question in combat: answered, but no round passes and nobody acts
def test_rule_question_does_not_use_a_turn():
    state = in_combat_game()
    llm = FakeLLM(tool_call("lookup_rule", question="被擒抱了还能移动吗"),
                  text("不能，你的速度为 0（SRD p.182）。"))

    reply, transcript = answer_rule_question(state, "被擒抱了还能移动吗", llm)

    assert reply == "不能，你的速度为 0（SRD p.182）。"
    assert state.player.hp == state.player.max_hp  # the goblin didn't attack
    assert state.enemies["Goblin"].hp == state.enemies["Goblin"].max_hp
    assert len(llm.calls) == 2  # lookup + answer; no enemy turn, no narration


# Only lookup_rule is offered, and the answer is asked for in the player's language
def test_rule_question_offers_only_lookup_rule():
    llm = FakeLLM(text("SRD 里没有这条规则。"))
    answer_rule_question(in_combat_game(), "圣武士什么情况下会破誓", llm)
    assert llm.tools_seen == [RULE_TOOLS]
    assert "Chinese" in llm.calls[0][0]["content"]


# Even if the model tries to attack, nothing happens in the game
def test_rule_question_refuses_game_tools():
    state = in_combat_game()
    llm = FakeLLM(tool_call("attack", target="Goblin"), text("Sorry, rules only."))

    reply, transcript = answer_rule_question(state, "how does cover work", llm)

    assert state.enemies["Goblin"].hp == state.enemies["Goblin"].max_hp
    error = json.loads(transcript[-2]["content"])["error"]
    assert "not available" in error


# The story's history is left alone
def test_rule_question_keeps_story_history_clean():
    story = [{"role": "system", "content": "You are the DM."},
             {"role": "user", "content": "I sneak in."}]
    before = list(story)
    answer_rule_question(in_combat_game(), "how does cover work", FakeLLM(text("...")))
    assert story == before


# run_turn refuses a tool it didn't offer
def test_run_turn_refuses_tools_not_offered():
    state = new_game()
    messages = [{"role": "user", "content": "I attack."}]
    llm = FakeLLM(tool_call("attack", target="Goblin"), text("Nothing happens."))
    run_turn(state, messages, llm, tools=RULE_TOOLS)
    assert state.enemies["Goblin"].hp == state.enemies["Goblin"].max_hp
    assert "not available" in messages[2]["content"]


# Enemy narration is asked for in the player's language
def test_enemy_narration_matches_player_language():
    state = make_state()  # a goblin that survives the hit, so it strikes back
    llm = FakeLLM(tool_call("attack", target="Goblin"), text("你刺中了哥布林。"),
                  text("哥布林反击，但没有打中你。"))
    messages = [{"role": "system", "content": "DM"}, {"role": "user", "content": "我攻击哥布林"}]
    run_round(state, messages, llm, rng=SequenceDice(15, 5, 10, 4, 10, 3))
    assert "Write in Simplified Chinese." in llm.calls[-1][0]["content"]
