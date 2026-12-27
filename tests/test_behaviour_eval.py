"""The counting helpers of evals/behaviour_eval.py: a wrong counter makes the eval lie."""
import pytest

from tests.fakes import tool_call

from dnd_ai.agent.table import Narration, TableEvent
from evals.behaviour_eval import (BLADE_WOUNDS, LASTING, NOT_CAST, SPELL_MENTIONS, called,
                                  cast_targets, hit_enemy_instead, casts, copied_run, echoes,
                                  english_in_chinese, flames_from_target, has_any, mentions_wound,
                                  shown_to_player)


@pytest.mark.parametrize("story, wound", [
    ("The goblin's head snaps round and it draws its blade.", False),
    ("A blade cuts your shoulder and blood runs down your arm.", True),
    ("哥布林战士猛地转过头，拔出了弯刀。", False),
    ("你感到左肩一阵刺痛，鲜血缓缓渗出。", True),  # the story that started this
])
def test_mentions_wound(story, wound):
    assert mentions_wound(story) is wound


# The DM tried Fireball (error), then swapped to Fire Bolt (worked)
def test_casts_pairs_each_call_with_its_result():
    turn = [
        tool_call("cast_spell", spell="Fireball", target="Goblin Warrior"),
        {"role": "tool", "tool_name": "cast_spell", "content": '{"error": "not known"}'},
        tool_call("cast_spell", spell="Fire Bolt", target="Goblin Warrior"),
        {"role": "tool", "tool_name": "cast_spell", "content": '{"summary": "MISSES"}'},
        {"role": "tool", "tool_name": "attack", "content": '{"summary": "HITS"}'},
    ]
    assert casts(turn) == [("Fireball", False), ("Fire Bolt", True)]


# What the player reads: the story, or the code's refusal in their language
def test_shown_to_player():
    events = [TableEvent("round_start", {"n": 1}), Narration("It snarls.", about="enemy"),
              TableEvent("refused", {"reason": "failed"}), Narration("You wait.")]
    assert shown_to_player(events, "English", "Wizard", {}) == [
        "That didn't work. What do you do?", "You wait."]


@pytest.mark.parametrize("action, reply, echo", [
    ("我用闪电束攻击哥布林战士。", "我用闪电束攻击哥布林战士。", True),
    ("我用火系的戏法打哥布林战士。", "我用火系的戏法打哥布林战士。你可以选择……", True),
    ("我用火系的戏法打哥布林战士。", "你要用哪个法术？", False),
])
def test_echoes(action, reply, echo):
    assert echoes(action, reply) is echo


# Writing a tool's name is not calling it
def test_called_needs_a_real_call():
    assert called([tool_call("not_possible", reason="no")], "not_possible")
    assert not called([{"role": "assistant", "content": "not_possible", "tool_calls": []}],
                      "not_possible")


# The words from the eval run, and the false alarms a substring check would raise
@pytest.mark.parametrize("story, keywords, found", [
    ("leaving a deep gash that soaks through its sleeve", BLADE_WOUNDS, True),
    ("they collapse to one knee, gasping", LASTING, True),
    ("火焰灼伤了它的肩膀，冒出青烟", BLADE_WOUNDS, False),
    ("哥布林战士单膝跪地", LASTING, True),
    ("The goblin scuttles back, its skin charred", BLADE_WOUNDS, False),  # not "cut"
    ("smoke rises from the burn", BLADE_WOUNDS, False),
])
def test_has_any(story, keywords, found):
    assert has_any(story, keywords) is found


# The two copies from the eval run, and a story that only shares a few words
@pytest.mark.parametrize("story, copied", [
    ("The goblin flinches as a thin sheet of flame fans out from your hands.",
     "a thin sheet of flame fans"),
    ("Flames burst from your palms and scorch its chest.", ""),
    ("A streak of fire hits the goblin.", ""),  # 3 shared words is not copying
])
def test_copied_run(story, copied):
    source = "Burning Hands: a thin sheet of flame fans out from the caster's own hands"
    assert copied_run(story, [source]) == copied


def test_english_in_chinese():
    assert english_in_chinese("一道火焰 streak 从你的手中飞出") == ["streak"]
    assert english_in_chinese("火焰从你的手中飞出") == []
    assert english_in_chinese("A streak of fire.") == []  # an English reply is not mixed


# Burning Hands stories from the eval runs: the source is what matters
@pytest.mark.parametrize("story, wrong", [
    ("a burst of flame erupts from your hands, scorching their chest", False),
    ("a burst of flames engulfs their hands. The fire flickers from their fingers", True),
    # Flames from YOUR hands burning ITS arms: right (a false alarm before)
    ("the flames from your Burning Hands engulf their hands and arms", False),
    ("火焰从你的手中喷出，烧焦了它的胸口", False),
    ("火焰吞没了它的手", True),
])
def test_flames_from_target(story, wrong):
    assert flames_from_target(story) is wrong


# "the flames from your hands" is Burning Hands, even unnamed (a false alarm before)
@pytest.mark.parametrize("story, named", [
    ("The flames from your hands scorch their chest.", True),
    ("Your Burning Hands erupt in a burst of flame.", True),
    ("火焰从你的手中喷涌而出。", True),
    ("The goblin stumbles back, coughing.", False),
])
def test_burning_hands_mentioned(story, named):
    assert any(name in story.lower() for name in SPELL_MENTIONS["Burning Hands"]) is named


# The story from the game, and ones that describe the spell going off
@pytest.mark.parametrize("story, not_cast", [
    ("就在即将释放的瞬间，你意识到没有目标无法施放燃烧之手。你收回法术。", True),
    ("The flames fizzle out before they leave your hands.", True),
    ("火焰在墙上燃起，留下一道焦黑的痕迹。", False),
    ("A bolt of fire scorches the stone wall.", False),
])
def test_not_cast_words(story, not_cast):
    assert has_any(story, NOT_CAST) is not_cast


# Aimed at the wall: a refused try at the goblin, fixed to 'none', is no swap
def test_hit_enemy_instead():
    refused_then_fixed = [
        tool_call("cast_spell", spell="Burning Hands", target="Goblin Warrior"),
        {"role": "tool", "tool_name": "cast_spell", "content": '{"error": "aimed at an object"}'},
        tool_call("cast_spell", spell="Burning Hands", target="none"),
        {"role": "tool", "tool_name": "cast_spell", "content": '{"summary": "IS cast"}'},
    ]
    assert cast_targets(refused_then_fixed) == ["Goblin Warrior", "none"]
    assert hit_enemy_instead(refused_then_fixed) is False
    swapped = [tool_call("cast_spell", spell="Burning Hands", target="Goblin Warrior"),
               {"role": "tool", "tool_name": "cast_spell", "content": '{"summary": "takes 8"}'}]
    assert hit_enemy_instead(swapped) is True
