"""The story guardrail on the player's turn, and targets the player didn't choose."""
import json

import pytest

from tests.fakes import FakeLLM, SequenceDice, text, tool_call

from dnd_ai.agent.judge import (OUTCOME_CORRECTION, PLAYER_JUDGE_PROMPT, PLAYER_JUDGE_TOOLS,
                                expected_outcome, guard_player_story, llm_says)
from dnd_ai.agent.round import run_round
from dnd_ai.agent.tools import aims_at_object, execute_tool
from tests.test_play_fixes import wizard_with_burning_hands
from tests.test_round import make_state, start


def tool_result(name, **content):
    return {"role": "tool", "tool_name": name, "content": json.dumps(content)}


# --- targets ------------------------------------------------------------------

@pytest.mark.parametrize("words, aimed", [
    ("对墙连续释放两次燃烧之手", True),            # the case from the game
    ("I cast Fire Bolt at the wall", True),
    ("I cast it at the stairs", True),
    ("对哥布林放火焰箭", False),
    ("放火焰箭", False),                            # no target named: the enemy
    ("对楼梯上的哥布林放火焰箭", False),            # an object AND the enemy: the enemy
    ("I cast at the chair", False),                 # "air" is not in "chair"
    ("", False),                                    # unknown: stand aside
])
def test_aims_at_object(words, aimed):
    state = make_state()
    state.enemy_aliases = {"哥布林": "Goblin"}
    state.player_words = words
    assert aims_at_object(state) is aimed


# Aimed at the wall, cast at the goblin: refused, nothing rolled, no fight;
# the DM is told to use 'none', and that works
def test_cast_at_enemy_when_aimed_at_wall():
    state = wizard_with_burning_hands()
    state.player_words = "对墙释放燃烧之手"
    wrong = json.loads(execute_tool(state, "cast_spell", {"spell": "Burning Hands", "target": "Goblin"},
                                    rng=SequenceDice()))
    assert "target 'none'" in wrong["error"]
    assert state.enemies["Goblin"].hp == 20 and state.in_combat is False
    assert state.player.spell_slots == {1: 2} and state.refusal is None  # the DM's mistake
    right = json.loads(execute_tool(state, "cast_spell", {"spell": "Burning Hands", "target": "none"},
                                    rng=SequenceDice()))
    assert "error" not in right and state.player.spell_slots == {1: 1}


def test_attack_when_aimed_at_object():
    state = make_state()
    state.player_words = "I hit the door with my sword"
    result = json.loads(execute_tool(state, "attack", {"target": "Goblin"}, rng=SequenceDice()))
    assert "aimed at an object" in result["error"] and state.in_combat is False


# --- what the code says happened -----------------------------------------------

@pytest.mark.parametrize("turn, outcome", [
    ([tool_result("cast_spell", summary="Goblin fails to resist and takes 8 damage.", damage=8)],
     ("hit", "Goblin fails to resist and takes 8 damage.")),
    ([tool_result("attack", summary="Rogue MISSES Goblin.", hit=False, damage=0)],
     ("miss", "Rogue MISSES Goblin.")),
    ([tool_result("cast_spell", summary="casts Fire Bolt: it MISSES.", damage=0)],
     ("miss", "casts Fire Bolt: it MISSES.")),
    ([tool_result("cast_spell", summary="Goblin resists and takes no damage.", damage=0)], None),
    ([tool_result("cast_spell", summary="The spell IS cast ... no creature is harmed.", damage=0)], None),
    ([tool_result("roll_check", total=12)], None),
    # A refused second try doesn't hide the first one's hit
    ([tool_result("cast_spell", summary="takes 8 damage.", damage=8),
      tool_result("cast_spell", error="already used their action")], ("hit", "takes 8 damage.")),
])
def test_expected_outcome(turn, outcome):
    assert expected_outcome(turn) == outcome


# --- the guardrail -------------------------------------------------------------

HIT_TURN = [tool_result("cast_spell", summary="Goblin fails to resist and takes 8 damage.", damage=8)]


# The case from the game: 8 damage, told as "no real harm" - rewritten to match
def test_guard_rewrites_a_contradiction():
    chat = FakeLLM(text("火焰灼伤了哥布林的手臂。"))
    judge = FakeLLM(tool_call("says_miss"))
    fixed = guard_player_story(make_state(), chat, judge, HIT_TURN, "火焰未能造成实质伤害。")
    assert fixed == "火焰灼伤了哥布林的手臂。"
    assert judge.calls[0][0]["content"] == PLAYER_JUDGE_PROMPT
    assert judge.tools_seen == [PLAYER_JUDGE_TOOLS]
    assert OUTCOME_CORRECTION.format(summary="Goblin fails to resist and takes 8 damage.") \
        in chat.calls[0][0]["content"]


@pytest.mark.parametrize("verdict", [tool_call("says_hit"), tool_call("says_unclear"), text("hmm")])
def test_guard_leaves_agreeing_or_unclear_stories(verdict):
    chat = FakeLLM()  # a rewrite would fail: there is nothing to play back
    assert guard_player_story(make_state(), chat, FakeLLM(verdict), HIT_TURN, "It burns.") is None


# Nothing to check: the judge isn't even asked
def test_guard_skips_turns_without_an_outcome():
    judge = FakeLLM()
    assert guard_player_story(make_state(), FakeLLM(), judge, [], "You look around.") is None
    assert judge.calls == []


# In a round: the player sees the fixed story; the first draft is kept beside it
def test_round_with_judge_fixes_the_story():
    state = make_state()
    llm = FakeLLM(tool_call("attack", target="Goblin"), text("Your blade misses it entirely."),
                  text("Your blade bites its arm."),   # the rewrite
                  text("The goblin misses."))           # its turn
    judge = FakeLLM(tool_call("says_miss"))
    messages = start("I stab the goblin.")
    result = run_round(state, messages, llm, rng=SequenceDice(5, 18, 15, 3, 2), judge_chat=judge)
    assert result.player_reply == "Your blade bites its arm."
    fixed = [m for m in messages if "story_fixed_from" in m]
    assert fixed[0]["story_fixed_from"] == "Your blade misses it entirely."


# Without a judge (tests, evals that don't want the cost) nothing is checked
def test_round_without_judge_checks_nothing():
    state = make_state()
    llm = FakeLLM(tool_call("attack", target="Goblin"), text("You miss."), text("It misses."))
    result = run_round(state, start("I stab the goblin."), llm, rng=SequenceDice(5, 18, 15, 3, 2))
    assert result.player_reply == "You miss."


# The judge's question can be changed; the enemy one stays the default
def test_llm_says_with_the_player_prompt():
    judge = FakeLLM(tool_call("says_hit"))
    assert llm_says("It burns.", judge, PLAYER_JUDGE_PROMPT, PLAYER_JUDGE_TOOLS) == "hit"
